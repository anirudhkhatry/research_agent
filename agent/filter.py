"""Keyword scoring and ranking for arXiv papers."""

from agent import Paper


def score_paper(paper: Paper, keywords: list[str]) -> float:
    """Score a paper based on keyword occurrences in title and abstract.

    Title matches are weighted 2x, abstract matches 1x.
    """
    title_lower = paper.title.lower()
    abstract_lower = paper.abstract.lower()
    total = 0.0
    for kw in keywords:
        kw_lower = kw.lower()
        total += title_lower.count(kw_lower) * 2
        total += abstract_lower.count(kw_lower) * 1
    return total


def filter_and_rank(papers: list[Paper], keywords: list[str], top_n: int) -> list[Paper]:
    """Score all papers, exclude zero-score papers, return top_n sorted descending."""
    for paper in papers:
        paper.score = score_paper(paper, keywords)

    scored = [p for p in papers if p.score > 0]
    scored.sort(key=lambda p: p.score, reverse=True)
    return scored[:top_n]
