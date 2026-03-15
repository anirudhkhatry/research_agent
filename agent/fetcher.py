"""arXiv paper fetcher — RSS-first with arXiv API date-range fallback."""

import logging
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone

import arxiv
import requests

from agent import Paper

logger = logging.getLogger(__name__)

RSS_BASE = "https://rss.arxiv.org/rss/"
RSS_NS = {
    "arxiv": "http://arxiv.org/schemas/atom",
    "dc": "http://purl.org/dc/elements/1.1/",
}


class FetcherError(Exception):
    pass


def fetch_daily_papers(config: dict, target_date: date) -> list[Paper]:
    """Fetch papers for target_date. RSS-first, API fallback."""
    categories = config["categories"]
    fetcher_cfg = config.get("fetcher", {})
    announce_types = fetcher_cfg.get("announce_types", ["new", "cross"])
    page_size = fetcher_cfg.get("page_size", 300)
    delay_seconds = fetcher_cfg.get("delay_seconds", 3.0)
    num_retries = fetcher_cfg.get("num_retries", 3)

    papers = _fetch_via_rss(categories, announce_types)

    if not papers:
        logger.info("RSS returned no papers — falling back to arXiv API for %s", target_date)
        papers = _fetch_via_api(categories, target_date, page_size, delay_seconds, num_retries)

    # Deduplicate by arxiv_id
    seen = set()
    unique = []
    for p in papers:
        if p.arxiv_id not in seen:
            seen.add(p.arxiv_id)
            unique.append(p)

    return unique


def _fetch_via_rss(categories: list[str], announce_types: list[str]) -> list[Paper]:
    """Fetch today's new/cross-listed papers from arXiv RSS feeds."""
    feed_id = "+".join(categories)
    url = f"{RSS_BASE}{feed_id}"
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("RSS fetch failed: %s", exc)
        return []

    try:
        root = ET.fromstring(resp.content)
    except ET.ParseError as exc:
        logger.warning("RSS parse error: %s", exc)
        return []

    channel = root.find("channel")
    if channel is None:
        return []

    papers = []
    for item in channel.findall("item"):
        paper = _rss_item_to_paper(item, RSS_NS, announce_types)
        if paper is not None:
            papers.append(paper)

    return papers


def _rss_item_to_paper(item_elem, ns: dict, announce_types: list[str]) -> "Paper | None":
    """Parse a single RSS <item> element into a Paper, or None if filtered out."""
    announce_type_elem = item_elem.find("arxiv:announce_type", ns)
    if announce_type_elem is None:
        return None
    if announce_type_elem.text not in announce_types:
        return None

    # Extract arxiv_id from <link> or <guid>
    link_elem = item_elem.find("link")
    guid_elem = item_elem.find("guid")
    abs_url = ""
    if link_elem is not None and link_elem.text:
        abs_url = link_elem.text.strip()
    elif guid_elem is not None and guid_elem.text:
        abs_url = guid_elem.text.strip()

    arxiv_id = abs_url.rstrip("/").split("/")[-1] if abs_url else ""
    if not arxiv_id:
        return None

    title_elem = item_elem.find("title")
    title = title_elem.text.strip() if title_elem is not None and title_elem.text else ""

    # Abstract is in <description>
    desc_elem = item_elem.find("description")
    abstract = desc_elem.text.strip() if desc_elem is not None and desc_elem.text else ""
    # Strip HTML tags from abstract (arXiv wraps in <p>)
    import re
    abstract = re.sub(r"<[^>]+>", "", abstract).strip()

    # Authors from <dc:creator>
    authors_elem = item_elem.find("dc:creator", ns)
    authors_text = authors_elem.text.strip() if authors_elem is not None and authors_elem.text else ""
    authors = [a.strip() for a in authors_text.split(",") if a.strip()]

    # Categories from <arxiv:primary_subject> and tags
    primary_elem = item_elem.find("arxiv:primary_subject", ns)
    primary_category = primary_elem.text.strip() if primary_elem is not None and primary_elem.text else ""
    # Extract just the category code (e.g. "cs.CL" from "cs.CL (Computation and Language)")
    if primary_category:
        primary_category = primary_category.split()[0]

    # All categories
    categories = []
    for cat_elem in item_elem.findall("category"):
        cat = cat_elem.get("term", "").strip()
        if cat:
            categories.append(cat)
    if not categories and primary_category:
        categories = [primary_category]

    pdf_url = abs_url.replace("/abs/", "/pdf/") if abs_url else ""

    # RSS items don't carry date — use today's date
    published = datetime.now(tz=timezone.utc)

    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        authors=authors,
        abstract=abstract,
        categories=categories,
        primary_category=primary_category,
        published=published,
        pdf_url=pdf_url,
        abs_url=abs_url,
    )


def _fetch_via_api(
    categories: list[str],
    target_date: date,
    page_size: int,
    delay_seconds: float,
    num_retries: int,
) -> list[Paper]:
    """Fetch papers via arXiv API for a specific date range."""
    date_str = target_date.strftime("%Y%m%d")
    cat_query = " OR ".join(f"cat:{c}" for c in categories)
    query = f"({cat_query}) AND submittedDate:[{date_str}0000 TO {date_str}2359]"

    client = arxiv.Client(
        page_size=page_size,
        delay_seconds=delay_seconds,
        num_retries=num_retries,
    )
    search = arxiv.Search(
        query=query,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    papers = []
    try:
        for result in client.results(search):
            papers.append(_arxiv_result_to_paper(result))
    except Exception as exc:
        raise FetcherError(f"arXiv API fetch failed: {exc}") from exc

    return papers


def _arxiv_result_to_paper(result: arxiv.Result) -> Paper:
    """Convert an arxiv.Result to a Paper dataclass."""
    arxiv_id = result.entry_id.rstrip("/").split("/")[-1]
    # Normalise to base id without version suffix
    arxiv_id = arxiv_id.split("v")[0]

    abs_url = result.entry_id
    pdf_url = result.pdf_url or abs_url.replace("/abs/", "/pdf/")

    # arxiv 2.x: primary_category is a Category object; categories is a list of strings
    raw_primary = result.primary_category
    primary_category = (
        raw_primary.category if hasattr(raw_primary, "category") else str(raw_primary or "")
    )
    categories = (
        list(result.categories) if result.categories else ([primary_category] if primary_category else [])
    )

    return Paper(
        arxiv_id=arxiv_id,
        title=result.title,
        authors=[str(a) for a in result.authors],
        abstract=result.summary,
        categories=categories,
        primary_category=primary_category,
        published=result.published or datetime.now(tz=timezone.utc),
        pdf_url=pdf_url,
        abs_url=abs_url,
    )
