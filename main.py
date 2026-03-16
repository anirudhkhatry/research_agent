#!/usr/bin/env python3
"""arXiv Daily Research Agent — CLI entrypoint and pipeline orchestrator."""

import argparse
import logging
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import yaml


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)


def _ts() -> str:
    """Current UTC time formatted as [HH:MM:SS]."""
    return datetime.now(tz=timezone.utc).strftime("[%H:%M:%S]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch, filter, download, summarize arXiv papers and render a newsletter."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Target date in YYYY-MM-DD format (default: today)",
    )
    parser.add_argument(
        "--llm",
        choices=["claude", "openai"],
        default=None,
        help="Override LLM provider from config",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and filter only; skip download, summarize, and newsletter write",
    )
    return parser.parse_args()


def load_config(config_path: str, args: argparse.Namespace) -> dict:
    """Load YAML config and apply CLI overrides."""
    path = Path(config_path)
    if not path.exists():
        print(f"ERROR: Config file not found: {config_path}", file=sys.stderr)
        sys.exit(2)

    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.llm:
        config["llm"] = args.llm

    # Validate required fields
    if "categories" not in config or not config["categories"]:
        print("ERROR: config.yaml must define at least one category", file=sys.stderr)
        sys.exit(2)
    if "keywords" not in config or not config["keywords"]:
        print("ERROR: config.yaml must define at least one keyword", file=sys.stderr)
        sys.exit(2)

    return config


def _validate_api_key(config: dict) -> None:
    """Check that the required API key env var is set. Exits with code 2 if missing."""
    llm = config.get("llm", "claude")
    if llm == "openai":
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            print(
                "ERROR: OPENAI_API_KEY environment variable is not set.",
                file=sys.stderr,
            )
            sys.exit(2)
    else:
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            print(
                "ERROR: ANTHROPIC_API_KEY environment variable is not set.",
                file=sys.stderr,
            )
            sys.exit(2)


def setup_output_dirs(output_dir: str, target_date: date) -> tuple[Path, Path]:
    """Create and return (date_dir, papers_dir)."""
    base = Path(output_dir)
    date_dir = base / target_date.strftime("%Y-%m-%d")
    papers_dir = date_dir / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)
    return date_dir, papers_dir


def main() -> int:
    args = parse_args()

    # Resolve target date
    if args.date:
        try:
            target_date = date.fromisoformat(args.date)
        except ValueError:
            print(f"ERROR: Invalid date format '{args.date}'. Use YYYY-MM-DD.", file=sys.stderr)
            return 2
    else:
        target_date = date.today()

    config = load_config(args.config, args)

    # Fail fast on missing API key (unless dry-run, which skips LLM)
    if not args.dry_run:
        _validate_api_key(config)

    output_dir = config.get("output_dir", "./output")
    date_dir, papers_dir = setup_output_dirs(output_dir, target_date)

    # --- Step 1: Fetch ---
    from agent.fetcher import fetch_daily_papers

    categories = config["categories"]
    cats_display = ", ".join(categories)
    print(f"{_ts()} Fetching papers for {target_date} ({cats_display})...")

    papers = fetch_daily_papers(config, target_date)
    total_fetched = len(papers)

    via = "RSS" if papers else "API"
    print(f"{_ts()} Fetched {total_fetched} papers via {via}")

    # --- Step 2: Filter ---
    from agent.filter import filter_and_rank

    keywords = config["keywords"]
    top_n = config.get("top_n", 10)
    ranked = filter_and_rank(papers, keywords, top_n)

    if ranked:
        print(f"{_ts()} Top {len(ranked)} after keyword filtering:")
        for i, p in enumerate(ranked, 1):
            print(f"  {i:2d}. [{p.score:.1f}] {p.title[:80]}")
    else:
        print(f"{_ts()} No papers matched the configured keywords.")

    # --- Dry-run exit ---
    if args.dry_run:
        print(f"{_ts()} Dry-run complete — skipping download, summarize, and newsletter write.")
        return 0

    # --- Step 3: Download ---
    from agent.downloader import download_papers

    downloader_cfg = config.get("downloader", {})
    timeout = downloader_cfg.get("timeout_seconds", 30)
    dl_retries = downloader_cfg.get("num_retries", 3)

    print(f"{_ts()} Downloading PDFs...")
    ranked = download_papers(ranked, Path(output_dir), target_date, timeout, dl_retries)
    downloaded = sum(1 for p in ranked if p.pdf_path)
    print(f"{_ts()} Downloaded {downloaded}/{len(ranked)} PDFs")

    # --- Step 4: Summarize ---
    from agent.summarizer import summarize_papers

    llm_label = config.get("llm", "claude")
    model_label = (
        config.get("openai_model", "gpt-4o")
        if llm_label == "openai"
        else config.get("claude_model", "claude-sonnet-4-6")
    )
    print(f"{_ts()} Summarizing ({model_label})...")
    ranked, cost_info = summarize_papers(ranked, config, Path(output_dir), target_date)
    print(
        f"{_ts()} Summarization done — "
        f"{cost_info['api_count']} API calls, "
        f"{cost_info['llm_cached_count']} LLM cached, {cost_info['disk_cached_count']} summary cached | "
        f"est. cost: ${cost_info['cost_usd']:.4f} USD"
    )

    # --- Step 4b: Render key figure pages (post-summarisation, using LLM page refs) ---
    from agent.downloader import render_figure_pages
    from agent.renderer import _parse_key_figures

    for paper in ranked:
        if not paper.pdf_path:
            continue
        # Pages the LLM called out explicitly
        key_pages = [p for p, _ in _parse_key_figures(paper.summary)] if paper.summary else []
        # Always include page 2 — almost always contains Figure 1 / system overview
        key_pages = list(set(key_pages + [2]))
        paper.figures = render_figure_pages(paper, papers_dir, key_pages)

    # --- Step 5: Render ---
    from agent.renderer import render_newsletter

    newsletter_path = date_dir / "newsletter.md"
    render_newsletter(ranked, config, target_date, total_fetched, newsletter_path, cost_info)
    print(f"{_ts()} Newsletter written: {newsletter_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
