"""Newsletter Markdown renderer."""

import re
from datetime import date, datetime, timezone
from pathlib import Path

from agent import Paper

CATEGORY_NAMES = {
    "cs.CL": "Computation & Language",
    "cs.PL": "Programming Languages",
    "cs.AI": "Artificial Intelligence",
    "cs.LG": "Machine Learning",
    "cs.CV": "Computer Vision",
    "cs.NE": "Neural and Evolutionary Computing",
    "cs.SE": "Software Engineering",
    "cs.CR": "Cryptography and Security",
    "cs.DS": "Data Structures and Algorithms",
    "cs.IR": "Information Retrieval",
}


def _category_display_name(cat: str) -> str:
    name = CATEGORY_NAMES.get(cat)
    if name:
        return f"{cat} ({name})"
    return cat


def _parse_key_figures(summary: str) -> list[tuple[int, str]]:
    """Extract (page_number, caption) pairs from the '## Key Figures' section."""
    match = re.search(r"##\s*Key Figures\s*\n(.*?)(?=\n##|\Z)", summary, re.DOTALL)
    if not match:
        return []
    block = match.group(1)
    results = []
    for line in block.splitlines():
        m = re.match(r"[-*]\s*[Pp]age\s+(\d+)\s*[:\-–]\s*(.+)", line.strip())
        if m:
            results.append((int(m.group(1)), m.group(2).strip()))
    return results


def _figures_for_page(page_num: int, figures: list[str]) -> list[str]:
    """Return rendered page images matching the given 1-based human page number."""
    return [f for f in figures if Path(f).stem.endswith(f"_render_p{page_num}")]


def _summary_without_key_figures(summary: str) -> str:
    """Strip the ## Key Figures section from the summary text (rendered separately)."""
    return re.sub(r"\n##\s*Key Figures\b.*", "", summary, flags=re.DOTALL).rstrip()


def _format_paper_section(paper: Paper, index: int, newsletter_dir: Path) -> str:
    authors_str = ", ".join(paper.authors[:5])
    if len(paper.authors) > 5:
        authors_str += " et al."

    summary_text = _summary_without_key_figures(paper.summary) if paper.summary else ""

    lines = [
        f"## {index}. [{paper.title}]({paper.abs_url})",
        f"**Authors:** {authors_str}",
        f"**Primary Category:** {paper.primary_category} | **Score:** {paper.score:.1f}",
        f"**PDF:** [Download]({paper.pdf_url})",
        "",
        summary_text if summary_text else "*No summary available.*",
    ]

    # Render key figures with LLM-provided captions and matched image files
    key_figures = _parse_key_figures(paper.summary) if paper.summary else []
    rendered_pages: set[int] = set()

    if key_figures and paper.figures:
        lines.append("")
        lines.append("### Key Figures")
        for page_num, caption in key_figures:
            page_imgs = _figures_for_page(page_num, paper.figures)
            if not page_imgs:
                continue
            rendered_pages.add(page_num)
            for fig_path in page_imgs:
                rel = Path(fig_path).relative_to(newsletter_dir)
                lines.append(
                    f'<figure>\n<img src="{rel}" alt="{caption}">\n'
                    f"<figcaption><em>{caption}</em></figcaption>\n</figure>"
                )
            lines.append("")

    # Page 2 overview figure (always rendered) shown separately if not already a key figure
    overview_imgs = [
        f for f in paper.figures
        if Path(f).stem.endswith("_render_p2") and 2 not in rendered_pages
    ]
    if overview_imgs:
        lines.append("")
        lines.append("### Overview Figure")
        for fig_path in overview_imgs:
            rel = Path(fig_path).relative_to(newsletter_dir)
            lines.append(
                f'<figure>\n<img src="{rel}" alt="Overview figure (page 2)">\n'
                f"<figcaption><em>Overview figure (page 2)</em></figcaption>\n</figure>"
            )
        lines.append("")

    lines += ["", "---"]
    return "\n".join(lines)


def render_newsletter(
    papers: list[Paper],
    config: dict,
    target_date: date,
    total_fetched: int,
    output_path: Path,
    cost_info: dict | None = None,
) -> Path:
    """Assemble and write the newsletter Markdown file. Always overwrites."""
    categories = config.get("categories", [])
    keywords = config.get("keywords", [])
    llm = config.get("llm", "claude")
    if llm == "openai":
        model = config.get("openai_model", "gpt-4o")
    else:
        model = config.get("claude_model", "claude-sonnet-4-6")

    generated_at = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    categories_display = ", ".join(_category_display_name(c) for c in categories)
    keywords_display = ", ".join(keywords)

    header_lines = [
        "# arXiv Daily Research Digest",
        f"**Date:** {target_date.strftime('%Y-%m-%d')}",
        f"**Categories:** {categories_display}",
        f"**Keywords:** {keywords_display}",
        f"**Papers found:** {total_fetched} total, {len(papers)} selected",
        "",
        "---",
        "",
    ]

    if not papers:
        body_lines = [
            "> No papers matched the configured keywords today.",
            "",
        ]
    else:
        body_lines = []
        for i, paper in enumerate(papers, start=1):
            body_lines.append(_format_paper_section(paper, i, output_path.parent))
            body_lines.append("")

    footer_lines = [
        f"*Generated by arXiv Research Agent on {generated_at}*",
        f"*LLM: {model} | Papers processed: {len(papers)}*",
    ]

    if cost_info:
        api_count        = cost_info.get("api_count", 0)
        disk_cached      = cost_info.get("disk_cached_count", 0)
        llm_cached       = cost_info.get("llm_cached_count", 0)
        input_tok        = cost_info.get("input_tokens", 0)
        output_tok       = cost_info.get("output_tokens", 0)
        cost_usd         = cost_info.get("cost_usd", 0.0)

        parts = [
            f"API calls: {api_count}",
            f"Cache hits: {llm_cached} prompt / {disk_cached} summary",
            f"Tokens: {input_tok:,} in / {output_tok:,} out",
            f"Est. cost: ${cost_usd:.4f} USD",
        ]
        footer_lines.append(f"*{' | '.join(parts)}*")

    content = "\n".join(header_lines + body_lines + footer_lines)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")

    return output_path
