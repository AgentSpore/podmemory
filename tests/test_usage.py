import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from uuid import uuid4

import pytest

from podmemory.api import usage
from podmemory.services.usage import DailyUsage

ORIGIN = "https://podmemory.agentspore.com"
HEADERS = {
    "Origin": ORIGIN,
    "User-Agent": "Mozilla/5.0 Chrome/130.0",
    "Sec-Fetch-Site": "same-origin",
}
URL = ORIGIN + "/api/usage"


def test_action(client, tmp_path, monkeypatch):
    monkeypatch.setattr(usage, "usage", DailyUsage(tmp_path))
    body = {"event": "cards", "day_id": str(uuid4()), "cohort": "d1"}
    for event in (
        "cards",
        "anki",
        "anki_saved",
        "open",
        "cards",
        "whisper_done",
        "reveal",
        "anki",
        "material",
    ):
        response = client.post(URL, headers=HEADERS, json={**body, "event": event})
        assert response.status_code == 204 and not response.content
    data = next(tmp_path.glob("*.json")).read_text()
    assert body["day_id"] not in data
    assert json.loads(data)["counts"] == dict(
        visits=1,
        d1=1,
        open=1,
        cards=1,
        anki=1,
        anki_any=1,
        anki_saved=1,
        cards_anki=1,
        whisper_done=1,
        whisper_cards=1,
        whisper_anki=1,
        reveal=1,
        cards_reveal=1,
        material=1,
        material_cards=1,
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"User-Agent": "Mozilla/5.0 HeadlessChrome/128.0"},
        {"User-Agent": "Mozilla/5.0 Chrome/2 Googlebot"},
        {"X-PM-Test": "1"},
        {"X-PM-Internal": "1"},
        {"DNT": "1"},
        {"Sec-GPC": "1"},
        {"Origin": "https://example.org"},
        {"Sec-Fetch-Site": "cross-site"},
    ],
)
def test_exclusions(client, tmp_path, monkeypatch, extra):
    monkeypatch.setattr(usage, "usage", DailyUsage(tmp_path))
    client.post(
        URL,
        headers=HEADERS | extra,
        json={"event": "open", "day_id": str(uuid4()), "cohort": "d7"},
    )
    assert not list(tmp_path.iterdir())


def test_no_free_text(client, tmp_path, monkeypatch):
    monkeypatch.setattr(usage, "usage", DailyUsage(tmp_path))
    body = {"event": "open", "day_id": str(uuid4()), "cohort": "first"}
    for extra in (
        {"event": "text"},
        {"event": []},
        {"day_id": "name"},
        {"text": "sample"},
        {"event": "x" * 180},
    ):
        response = client.post(URL, headers=HEADERS, json=body | extra)
        assert not response.content
    assert not list(tmp_path.iterdir())


def test_parallel_and_midnight(tmp_path):
    counter = DailyUsage(tmp_path)
    visitors = [uuid4() for _ in range(10)]
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                lambda v: counter.record(date(2027, 1, 1), v, "open", "first"),
                visitors * 3,
            )
        )
    counter.record(date(2027, 1, 2), visitors[0], "open", "d1")
    assert json.loads((tmp_path / "2027-01-01.json").read_text())["counts"] == dict(
        open=10, visits=10, first=10
    )
    assert json.loads((tmp_path / "2027-01-02.json").read_text())["counts"] == dict(
        open=1, visits=1, d1=1
    )
