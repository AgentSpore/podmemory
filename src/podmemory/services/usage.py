"""One worker, UTC browser-days. Only aggregate counters leave memory."""

import json
from collections import Counter
from datetime import date
from pathlib import Path
from threading import Lock
from uuid import UUID, uuid4

LIMIT = 10_000
PAIRS = {
    "material_cards": {"material", "cards"},
    "cards_anki": {"cards", "anki"},
    "whisper_cards": {"whisper_done", "cards"},
    "whisper_anki": {"whisper_done", "cards", "anki"},
    "cards_reveal": {"cards", "reveal"},
}
EVENTS = frozenset(
    {
        "open",
        "material",
        "whisper_start",
        "whisper_done",
        "cards",
        "reveal",
        "anki",
        "anki_saved",
    }
)
COHORTS = frozenset({"first", "d1", "d7", "other"})


class DailyUsage:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.run = uuid4().hex
        self.lock = Lock()
        self.day = date.min
        self.actions: dict[UUID, set[str]] = {}
        self.totals: Counter[str] = Counter()

    def record(self, today: date, visitor: UUID, event: str, cohort: str) -> None:
        with self.lock:
            if today < self.day:
                return
            if today > self.day:
                self.actions.clear()
                self.totals.clear()
                self.day = today
            previous = self.actions.get(visitor, set())
            if event in previous or (not previous and len(self.actions) >= LIMIT):
                return
            current = previous | {event}
            totals = self.totals.copy()
            if not previous:
                totals.update(("visits", cohort))
            totals[event] += 1
            if event in {"anki", "anki_saved"} and not previous.intersection(
                {"anki", "anki_saved"}
            ):
                totals["anki_any"] += 1
            for key, required in PAIRS.items():
                if required <= current and not required <= previous:
                    totals[key] += 1
            self._publish(totals)
            self.actions[visitor] = current
            self.totals = totals

    def _publish(self, totals: Counter[str]) -> None:
        self.directory.mkdir(mode=0o700, exist_ok=True)
        dst = self.directory / f"{self.day}.json"
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"run": self.run, "day": str(self.day), "counts": totals})
        )
        tmp.replace(dst)
