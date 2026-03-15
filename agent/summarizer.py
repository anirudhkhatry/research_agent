"""LLM-based paper summarizer with per-paper caching and retry logic."""

import logging
from datetime import date
from pathlib import Path

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from agent import Paper
from agent.downloader import extract_text

logger = logging.getLogger(__name__)

SUMMARY_UNAVAILABLE = "Summary unavailable due to API error."

SYSTEM_PROMPT = (
    "You are a research assistant summarizing academic papers for a daily newsletter. "
    "Be precise, technical, and concise."
)

USER_PROMPT_TEMPLATE = """\
Title: {title}
Authors: {authors}
Categories: {categories}
Abstract: {abstract}
Paper text excerpt: {pdf_text}
User's interest keywords: {keywords}

Produce output in exactly this format:
## Summary
[3-5 sentences on core contribution and method]
## Key Ideas
- [up to 5 bullet points]
## Relevance
[1-2 sentences on keyword relevance]"""


def summarize_papers(
    papers: list[Paper],
    config: dict,
    output_dir: Path,
    target_date: date,
) -> list[Paper]:
    """Summarize all papers. Reads/writes per-paper .summary.md cache."""
    papers_dir = output_dir / target_date.strftime("%Y-%m-%d") / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)

    summarizer_cfg = config.get("summarizer", {})
    pdf_text_chars = summarizer_cfg.get("pdf_text_chars", 8000)
    keywords = config.get("keywords", [])

    for paper in papers:
        cache_path = papers_dir / f"{paper.arxiv_id}.summary.md"

        if cache_path.exists():
            logger.info("Using cached summary for %s", paper.arxiv_id)
            paper.summary = cache_path.read_text(encoding="utf-8")
            continue

        # Get PDF text (or fall back to abstract)
        pdf_text = ""
        if paper.pdf_path:
            pdf_text = extract_text(Path(paper.pdf_path), char_limit=pdf_text_chars)
        if not pdf_text:
            logger.info("No PDF text for %s — using abstract", paper.arxiv_id)
            pdf_text = paper.abstract

        try:
            summary = summarize_paper(paper, pdf_text, keywords, config)
        except Exception as exc:
            logger.warning("Summarization failed for %s: %s", paper.arxiv_id, exc)
            summary = SUMMARY_UNAVAILABLE

        paper.summary = summary
        cache_path.write_text(summary, encoding="utf-8")

    return papers


def summarize_paper(
    paper: Paper,
    pdf_text: str,
    keywords: list[str],
    config: dict,
) -> str:
    """Dispatch to the configured LLM provider."""
    llm = config.get("llm", "claude")
    max_tokens = config.get("llm_max_tokens", 1024)

    if llm == "openai":
        model = config.get("openai_model", "gpt-4o")
        return _summarize_openai(paper, pdf_text, keywords, model, max_tokens)
    else:
        model = config.get("claude_model", "claude-sonnet-4-6")
        return _summarize_claude(paper, pdf_text, keywords, model, max_tokens)


def _build_user_prompt(paper: Paper, pdf_text: str, keywords: list[str]) -> str:
    return USER_PROMPT_TEMPLATE.format(
        title=paper.title,
        authors=", ".join(paper.authors),
        categories=", ".join(paper.categories),
        abstract=paper.abstract,
        pdf_text=pdf_text,
        keywords=", ".join(keywords),
    )


def _summarize_claude(
    paper: Paper,
    pdf_text: str,
    keywords: list[str],
    model: str,
    max_tokens: int,
) -> str:
    import anthropic

    try:
        from anthropic import RateLimitError
    except ImportError:
        RateLimitError = Exception

    @retry(
        retry=retry_if_exception_type(RateLimitError),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=4, max=120),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call() -> str:
        client = anthropic.Anthropic()
        message = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": _build_user_prompt(paper, pdf_text, keywords)}],
        )
        return message.content[0].text

    return _call()


def _summarize_openai(
    paper: Paper,
    pdf_text: str,
    keywords: list[str],
    model: str,
    max_tokens: int,
) -> str:
    import openai

    try:
        from openai import RateLimitError
    except ImportError:
        RateLimitError = Exception

    @retry(
        retry=retry_if_exception_type(RateLimitError),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=4, max=120),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call() -> str:
        client = openai.OpenAI()
        response = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(paper, pdf_text, keywords)},
            ],
        )
        return response.choices[0].message.content

    return _call()
