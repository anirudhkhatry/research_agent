"""LLM-based paper summarizer with per-paper caching, cost tracking, and retry logic."""

import base64
import hashlib
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from agent import Paper

logger = logging.getLogger(__name__)

SUMMARY_UNAVAILABLE = "Summary unavailable due to API error."

# Pricing per 1M tokens (USD). Update if Anthropic/OpenAI change rates.
MODEL_PRICING = {
    "claude-sonnet-4-6": {"input": 3.00,  "output": 15.00},
    "claude-opus-4-6":   {"input": 15.00, "output": 75.00},
    "claude-haiku-4-5":  {"input": 0.25,  "output": 1.25},
    "gpt-4o":            {"input": 2.50,  "output": 10.00},
    "gpt-4o-mini":       {"input": 0.15,  "output": 0.60},
    "gpt-5":             {"input": 2.50,  "output": 10.00},
}

# OpenAI models that accept native PDF via the "file" content block.
# Older models (gpt-4o, gpt-4o-mini) receive rendered page images instead.
OPENAI_NATIVE_PDF_MODELS = {"gpt-5"}

_DEFAULT_SYSTEM_PROMPT = (
    "You are a research assistant summarizing academic papers for a daily newsletter. "
    "Be precise, technical, and concise."
)

_DEFAULT_PROMPT_WITH_CONTENT = """\
Title: {title}
Authors: {authors}
Categories: {categories}
User's interest keywords: {keywords}

Analyze this paper and produce output in EXACTLY this format with NO deviations:

## Summary
[2-3 sentences: what problem is solved and what is the core method/approach]

## Method
[2-3 sentences on the technical approach — architecture, training setup, key design choices]

## Results
[Key quantitative results: benchmarks, metrics, comparisons to baselines — include numbers]

## Key Ideas
- [up to 5 bullet points — concrete and specific, not generic]

## Limitations / Future Work
[1-2 sentences the authors themselves acknowledge]

## Relevance
[1-2 sentences on which of the user's keywords this paper addresses and why it matters]

## Key Figures
[List the most important figures or tables that illustrate the method or results. \
For each, output exactly one line in this format:
- Page <N>: <one sentence describing what this figure/table shows and why it matters>
Only include figures that genuinely aid understanding. Use the actual page number where \
the figure appears in the PDF. If no figures are relevant, write: none]"""

_DEFAULT_PROMPT_ABSTRACT_ONLY = """\
Title: {title}
Authors: {authors}
Categories: {categories}
Abstract: {abstract}
User's interest keywords: {keywords}

Only the abstract is available (PDF could not be downloaded). Based on it, produce output \
in EXACTLY this format:

## Summary
[2-3 sentences: what problem is solved and what is the core method/approach]

## Key Ideas
- [up to 5 bullet points inferred from the abstract]

## Relevance
[1-2 sentences on which of the user's keywords this paper addresses and why it matters]"""


def _get_prompts(config: dict) -> tuple[str, str, str]:
    """Return (system, with_content, abstract_only) prompts from config or defaults."""
    p = config.get("summarizer", {}).get("prompts", {})
    return (
        p.get("system", _DEFAULT_SYSTEM_PROMPT).strip(),
        p.get("with_content", _DEFAULT_PROMPT_WITH_CONTENT).strip(),
        p.get("abstract_only", _DEFAULT_PROMPT_ABSTRACT_ONLY).strip(),
    )


def _calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODEL_PRICING.get(model)
    if not pricing:
        return 0.0
    return (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000


def _llm_cache_key(model: str, system_prompt: str, user_prompt: str, pdf_path: str = "") -> str:
    """SHA256 of all LLM inputs. Same prompt + same PDF → same key → no API call."""
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(b"\0")
    h.update(system_prompt.encode())
    h.update(b"\0")
    h.update(user_prompt.encode())
    if pdf_path and Path(pdf_path).exists():
        h.update(b"\0")
        h.update(Path(pdf_path).read_bytes())
    return h.hexdigest()


def _llm_cache_get(cache_dir: Path, key: str) -> str | None:
    """Return cached summary string, or None on miss."""
    cache_file = cache_dir / key[:2] / f"{key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))["summary"]
    return None


def _llm_cache_put(cache_dir: Path, key: str, summary: str, model: str) -> None:
    """Write a summary to the local LLM cache."""
    cache_file = cache_dir / key[:2] / f"{key}.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps({
            "summary": summary,
            "model": model,
            "cached_at": datetime.now(tz=timezone.utc).isoformat(),
        }, ensure_ascii=False),
        encoding="utf-8",
    )


def summarize_papers(
    papers: list[Paper],
    config: dict,
    output_dir: Path,
    target_date: date,
) -> tuple[list[Paper], dict]:
    """Summarize all papers. Returns (papers, cost_info).

    cost_info keys: model, input_tokens, output_tokens, cost_usd, cached_count, api_count
    """
    papers_dir = output_dir / target_date.strftime("%Y-%m-%d") / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)

    summarizer_cfg = config.get("summarizer", {})
    pdf_text_chars = summarizer_cfg.get("pdf_text_chars", 8000)
    keywords = config.get("keywords", [])
    llm = config.get("llm", "claude")
    model = (
        config.get("openai_model", "gpt-4o")
        if llm == "openai"
        else config.get("claude_model", "claude-sonnet-4-6")
    )

    llm_cache_dir = Path(config.get("summarizer", {}).get("llm_cache_dir", "./output/llm_cache"))
    llm_cache_dir.mkdir(parents=True, exist_ok=True)

    total_input_tokens = 0
    total_output_tokens = 0
    disk_cached_count = 0  # .summary.md hits (per-paper cache)
    llm_cached_count = 0   # local LLM prompt cache hits
    api_count = 0

    for paper in papers:
        cache_path = papers_dir / f"{paper.arxiv_id}.summary.md"

        if cache_path.exists():
            logger.info("Using summary cache for %s", paper.arxiv_id)
            paper.summary = cache_path.read_text(encoding="utf-8")
            disk_cached_count += 1
            continue

        if not paper.pdf_path:
            logger.info("No PDF for %s — using abstract only", paper.arxiv_id)

        try:
            summary, usage = summarize_paper(paper, keywords, config, llm_cache_dir)
            total_input_tokens  += usage.get("input_tokens", 0)
            total_output_tokens += usage.get("output_tokens", 0)
            if usage.get("llm_cache_hit"):
                llm_cached_count += 1
            else:
                api_count += 1
        except Exception as exc:
            logger.warning("Summarization failed for %s: %s", paper.arxiv_id, exc)
            summary = SUMMARY_UNAVAILABLE

        paper.summary = summary
        cache_path.write_text(summary, encoding="utf-8")

    cost_usd = _calculate_cost(model, total_input_tokens, total_output_tokens)
    cost_info = {
        "model": model,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "cost_usd": cost_usd,
        "disk_cached_count": disk_cached_count,
        "llm_cached_count": llm_cached_count,
        "api_count": api_count,
    }

    logger.info(
        "Summarization complete — %d API calls, %d LLM cache hits, %d summary cache hits | "
        "tokens: %d in / %d out | cost: $%.4f",
        api_count, llm_cached_count, disk_cached_count,
        total_input_tokens, total_output_tokens, cost_usd,
    )

    return papers, cost_info


def summarize_paper(
    paper: Paper,
    keywords: list[str],
    config: dict,
    cache_dir: Path | None = None,
) -> tuple[str, dict]:
    """Dispatch to the configured LLM. Returns (summary_text, usage_dict)."""
    llm = config.get("llm", "claude")
    max_tokens = config.get("llm_max_tokens", 1024)
    max_pages = config.get("summarizer", {}).get("max_pdf_pages", 8)
    system_prompt, prompt_with_content, prompt_abstract_only = _get_prompts(config)

    if llm == "openai":
        model = config.get("openai_model", "gpt-4o")
        return _summarize_openai(
            paper, keywords, model, max_tokens, max_pages,
            system_prompt, prompt_with_content, prompt_abstract_only,
            cache_dir,
        )
    else:
        model = config.get("claude_model", "claude-sonnet-4-6")
        return _summarize_claude(
            paper, keywords, model, max_tokens,
            system_prompt, prompt_with_content, prompt_abstract_only,
            cache_dir,
        )


def _summarize_claude(
    paper: Paper,
    keywords: list[str],
    model: str,
    max_tokens: int,
    system_prompt: str,
    prompt_with_content: str,
    prompt_abstract_only: str,
    cache_dir: Path | None = None,
) -> tuple[str, dict]:
    import anthropic

    try:
        from anthropic import RateLimitError
    except ImportError:
        RateLimitError = Exception

    # Build the user prompt text first so we can compute the cache key
    if paper.pdf_path and Path(paper.pdf_path).exists():
        prompt_text = prompt_with_content.format(
            title=paper.title,
            authors=", ".join(paper.authors),
            categories=", ".join(paper.categories),
            keywords=", ".join(keywords),
        )
    else:
        prompt_text = prompt_abstract_only.format(
            title=paper.title,
            authors=", ".join(paper.authors),
            categories=", ".join(paper.categories),
            abstract=paper.abstract,
            keywords=", ".join(keywords),
        )

    # Local prompt cache check
    if cache_dir is not None:
        key = _llm_cache_key(model, system_prompt, prompt_text, paper.pdf_path)
        cached = _llm_cache_get(cache_dir, key)
        if cached is not None:
            logger.info("LLM cache hit for %s", paper.arxiv_id)
            return cached, {"input_tokens": 0, "output_tokens": 0, "llm_cache_hit": True}
    else:
        key = None

    @retry(
        retry=retry_if_exception_type(RateLimitError),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=4, max=120),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call() -> tuple[str, dict]:
        client = anthropic.Anthropic()
        content: list[dict] = []

        if paper.pdf_path and Path(paper.pdf_path).exists():
            pdf_bytes = Path(paper.pdf_path).read_bytes()
            content.append({
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": base64.standard_b64encode(pdf_bytes).decode("utf-8"),
                },
            })
        content.append({"type": "text", "text": prompt_text})

        message = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": content}],
        )
        usage = {
            "input_tokens":  message.usage.input_tokens,
            "output_tokens": message.usage.output_tokens,
            "llm_cache_hit": False,
        }
        return message.content[0].text, usage

    summary, usage = _call()
    if cache_dir is not None and key:
        _llm_cache_put(cache_dir, key, summary, model)
    return summary, usage


def _render_pdf_pages(pdf_path: Path, max_pages: int, dpi: int = 150) -> list[str]:
    """Render PDF pages as base64-encoded PNG strings using PyMuPDF."""
    try:
        import pymupdf  # type: ignore

        doc = pymupdf.open(str(pdf_path))
        pages_b64 = []
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            pixmap = page.get_pixmap(dpi=dpi)
            png_bytes = pixmap.tobytes("png")
            pages_b64.append(base64.standard_b64encode(png_bytes).decode("utf-8"))
        doc.close()
        return pages_b64
    except Exception as exc:
        logger.warning("PDF page rendering failed for %s: %s", pdf_path, exc)
        return []


def _summarize_openai(
    paper: Paper,
    keywords: list[str],
    model: str,
    max_tokens: int,
    max_pages: int,
    system_prompt: str,
    prompt_with_content: str,
    prompt_abstract_only: str,
    cache_dir: Path | None = None,
) -> tuple[str, dict]:
    import openai

    try:
        from openai import RateLimitError
    except ImportError:
        RateLimitError = Exception

    has_pdf = paper.pdf_path and Path(paper.pdf_path).exists()

    # Build prompt text up front so we can cache-key on it
    if has_pdf and model in OPENAI_NATIVE_PDF_MODELS:
        prompt_text = prompt_with_content.format(
            title=paper.title, authors=", ".join(paper.authors),
            categories=", ".join(paper.categories), keywords=", ".join(keywords),
        )
    elif has_pdf:
        pages_b64 = _render_pdf_pages(Path(paper.pdf_path), max_pages)
        prompt_text = (prompt_with_content if pages_b64 else prompt_abstract_only).format(
            title=paper.title, authors=", ".join(paper.authors),
            categories=", ".join(paper.categories),
            abstract=paper.abstract, keywords=", ".join(keywords),
        )
    else:
        pages_b64 = []
        prompt_text = prompt_abstract_only.format(
            title=paper.title, authors=", ".join(paper.authors),
            categories=", ".join(paper.categories),
            abstract=paper.abstract, keywords=", ".join(keywords),
        )

    # Local prompt cache check
    if cache_dir is not None:
        key = _llm_cache_key(model, system_prompt, prompt_text, paper.pdf_path)
        cached_resp = _llm_cache_get(cache_dir, key)
        if cached_resp is not None:
            logger.info("LLM cache hit for %s", paper.arxiv_id)
            return cached_resp, {"input_tokens": 0, "output_tokens": 0, "llm_cache_hit": True}
    else:
        key = None

    @retry(
        retry=retry_if_exception_type(RateLimitError),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=4, max=120),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call() -> tuple[str, dict]:
        client = openai.OpenAI()
        content: list[dict] = []

        if has_pdf and model in OPENAI_NATIVE_PDF_MODELS:
            pdf_bytes = Path(paper.pdf_path).read_bytes()
            b64 = base64.standard_b64encode(pdf_bytes).decode("utf-8")
            content.append({
                "type": "file",
                "file": {"filename": f"{paper.arxiv_id}.pdf", "file_data": f"data:application/pdf;base64,{b64}"},
            })
        elif has_pdf and pages_b64:
            for page_b64 in pages_b64:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{page_b64}", "detail": "high"}})
        elif has_pdf and not pages_b64:
            logger.warning("Page rendering failed for %s, using abstract", paper.arxiv_id)

        content.append({"type": "text", "text": prompt_text})

        response = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        )
        usage = {
            "input_tokens":  response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
            "llm_cache_hit": False,
        }
        return response.choices[0].message.content, usage

    summary, usage = _call()
    if cache_dir is not None and key:
        _llm_cache_put(cache_dir, key, summary, model)
    return summary, usage
