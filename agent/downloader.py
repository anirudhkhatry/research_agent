"""PDF downloader and text extractor for arXiv papers."""

import logging
import re
from datetime import date
from pathlib import Path

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, before_sleep_log

from agent import Paper

logger = logging.getLogger(__name__)


def _title_slug(title: str, n: int = 5) -> str:
    """Return the first n words of title joined by underscores, sanitized for filenames."""
    words = title.split()[:n]
    sanitized = [re.sub(r"[^A-Za-z0-9]+", "", w) for w in words]
    sanitized = [w for w in sanitized if w]  # drop empty strings
    return "_".join(sanitized)


def _paper_filename(paper: Paper) -> str:
    """Build the PDF filename: {arxiv_id}_{first_5_title_words}.pdf"""
    slug = _title_slug(paper.title)
    return f"{paper.arxiv_id}_{slug}.pdf" if slug else f"{paper.arxiv_id}.pdf"


def download_papers(
    papers: list[Paper],
    output_dir: Path,
    target_date: date,
    timeout: int = 30,
    num_retries: int = 3,
) -> list[Paper]:
    """Download PDFs for all papers. Idempotent — skips already-downloaded files."""
    papers_dir = output_dir / target_date.strftime("%Y-%m-%d") / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)

    success = 0
    for paper in papers:
        dest_path = papers_dir / _paper_filename(paper)
        if dest_path.exists():
            logger.info("Skipping %s (already downloaded)", paper.arxiv_id)
            paper.pdf_path = str(dest_path)
            success += 1
        else:
            ok = _download_one(paper, dest_path, timeout, num_retries)
            if ok:
                paper.pdf_path = str(dest_path)
                success += 1
            else:
                logger.warning("Failed to download PDF for %s — will use abstract", paper.arxiv_id)

    logger.info("Downloaded %d/%d PDFs", success, len(papers))
    return papers


def _download_one(paper: Paper, dest_path: Path, timeout: int, num_retries: int) -> bool:
    """Download a single PDF with exponential-backoff retry. Returns True on success."""

    @retry(
        stop=stop_after_attempt(num_retries),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=False,
    )
    def _attempt() -> bool:
        resp = requests.get(paper.pdf_url, stream=True, timeout=timeout)
        resp.raise_for_status()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                f.write(chunk)
        return True

    try:
        return _attempt()
    except Exception as exc:
        logger.warning("Download failed for %s after retries: %s", paper.arxiv_id, exc)
        return False


def _render_page_clipped(page, dpi: int = 150):
    """Render a page cropped to its image content area, with padding for captions.

    If the page contains image objects, clips to the union of their bounding rects
    plus padding so surrounding text (captions, labels) is included but blank margins
    and unrelated body text are excluded.
    Falls back to full-page render for text-only pages (e.g. pure tables).
    """
    import pymupdf  # type: ignore

    # Collect bounding rects of all image objects placed on this page
    image_rects = []
    for img in page.get_images(full=True):
        xref = img[0]
        for rect in page.get_image_rects(xref):
            if not rect.is_empty:
                image_rects.append(rect)

    if not image_rects:
        # No image objects — try PyMuPDF table detection for text-drawn tables
        try:
            tables = page.find_tables()
            table_rects = [t.bbox for t in tables.tables] if tables.tables else []
        except Exception:
            table_rects = []

        if table_rects:
            clip = pymupdf.Rect(table_rects[0])
            for r in table_rects[1:]:
                clip = clip | pymupdf.Rect(r)
            page_rect = page.rect
            pad_h, pad_above, pad_below = 15, 30, 15  # more above to capture table caption
            clip = pymupdf.Rect(
                max(page_rect.x0, clip.x0 - pad_h),
                max(page_rect.y0, clip.y0 - pad_above),
                min(page_rect.x1, clip.x1 + pad_h),
                min(page_rect.y1, clip.y1 + pad_below),
            )
            return page.get_pixmap(dpi=dpi, clip=clip)

        # No images and no tables — render full page at slightly lower DPI
        return page.get_pixmap(dpi=120)

    # Union all image rects into one bounding box
    clip = image_rects[0]
    for r in image_rects[1:]:
        clip = clip | r

    # Expand: more padding below to capture figure captions, less above
    page_rect = page.rect
    pad_h = 15   # horizontal padding (points)
    pad_above = 15
    pad_below = 40  # extra room for caption text below the figure
    clip = pymupdf.Rect(
        max(page_rect.x0, clip.x0 - pad_h),
        max(page_rect.y0, clip.y0 - pad_above),
        min(page_rect.x1, clip.x1 + pad_h),
        min(page_rect.y1, clip.y1 + pad_below),
    )
    return page.get_pixmap(dpi=dpi, clip=clip)


def render_figure_pages(
    paper: Paper,
    papers_dir: Path,
    key_pages: list[int],
    dpi: int = 150,
) -> list[str]:
    """Render specific PDF pages as PNG images using PyMuPDF's compositor.

    key_pages must use 1-based human page numbers (matching what the LLM reports).
    Unlike extracting raw image objects, page rendering composites all elements
    (sub-figures, text, labels) exactly as they appear on the printed page.
    Idempotent: skips pages whose render file already exists.
    Returns saved file paths in page order.
    """
    if not paper.pdf_path or not Path(paper.pdf_path).exists():
        return []

    try:
        import pymupdf  # type: ignore

        doc = pymupdf.open(str(paper.pdf_path))
        num_pages = len(doc)
        saved: list[str] = []

        for page_num in sorted(set(key_pages)):
            idx = page_num - 1  # LLM uses 1-based; PyMuPDF uses 0-based
            if idx < 0 or idx >= num_pages:
                logger.debug("Page %d out of range for %s (%d pages)", page_num, paper.arxiv_id, num_pages)
                continue
            img_path = papers_dir / f"{paper.arxiv_id}_render_p{page_num}.png"
            if not img_path.exists():
                pixmap = _render_page_clipped(doc[idx], dpi)
                img_path.write_bytes(pixmap.tobytes("png"))
            saved.append(str(img_path))

        doc.close()
        logger.info("Rendered %d figure pages for %s", len(saved), paper.arxiv_id)
        return saved
    except Exception as exc:
        logger.warning("Page rendering failed for %s: %s", paper.arxiv_id, exc)
        return []


def extract_text(pdf_path: Path, char_limit: int = 8000) -> str:
    """Extract text from a PDF file using PyMuPDF. Returns empty string on failure."""
    try:
        import pymupdf  # type: ignore

        doc = pymupdf.open(str(pdf_path))
        text = "".join(page.get_text() for page in doc)
        doc.close()
        return text[:char_limit]
    except Exception as exc:
        logger.warning("PDF text extraction failed for %s: %s", pdf_path, exc)
        return ""
