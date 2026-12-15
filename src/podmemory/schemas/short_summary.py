"""Strict output shared by providers that return short summaries."""

import json
from pydantic import BaseModel, ConfigDict


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)


class _Card(_Record):
    q: str
    a: str


class ShortSummary(_Record):
    title: str
    tldr: str
    key_insights: list[str]
    flashcards: list[_Card]


def validate_summary(content: str) -> str:
    summary = ShortSummary.model_validate(json.loads(content))
    if not (
        summary.title and summary.tldr and summary.key_insights and summary.flashcards
    ):
        raise ValueError("Incomplete summary")
    if not all(summary.key_insights) or not all(
        c.q and c.a for c in summary.flashcards
    ):
        raise ValueError("Incomplete summary")
    return summary.model_dump_json()
