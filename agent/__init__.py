from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Paper:
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    primary_category: str
    published: datetime
    pdf_url: str
    abs_url: str
    score: float = 0.0
    summary: str = ""
    pdf_path: str = ""
    figures: list[str] = field(default_factory=list)  # paths to extracted figure images
