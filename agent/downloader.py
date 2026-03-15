"""PDF downloader and text extractor for arXiv papers."""

import logging
from datetime import date
from pathlib import Path

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, before_sleep_log

from agent import Paper

logger = logging.getLogger(__name__)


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
        dest_path = papers_dir / f"{paper.arxiv_id}.pdf"
        if dest_path.exists():
            logger.info("Skipping %s (already downloaded)", paper.arxiv_id)
            paper.pdf_path = str(dest_path)
            success += 1
            continue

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
