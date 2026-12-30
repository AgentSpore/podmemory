"""Verify exported Anki decks contain the submitted cards."""

import io
import sqlite3
import tempfile
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

CARDS = [
    {"q": "What is photosynthesis?", "a": "Plants turn light into chemical energy."},
    {"q": "What is 水?", "a": "Water — 水 (mizu)."},
    {"q": "Who wrote «Война и мир»?", "a": "Лев Толстой."},
    {"q": "¿Dónde está el café?", "a": "Café — где-то рядом ☕."},
]


def export_deck(client: TestClient, cards, title="Synthetic Deck"):
    return client.post(
        "/api/export/anki",
        json={"title": title, "flashcards": cards},
    )


def read_notes_and_cards(archive: zipfile.ZipFile, directory: Path):
    """Extract the collection and read the note fields and card rows."""
    names = archive.namelist()
    collection_name = next(
        (name for name in ("collection.anki2", "collection.anki21") if name in names),
        None,
    )
    assert collection_name is not None, names
    archive.extract(collection_name, directory)
    connection = sqlite3.connect(directory / collection_name)
    try:
        notes = connection.execute(
            "SELECT id, flds FROM notes ORDER BY id"
        ).fetchall()
        cards = connection.execute(
            "SELECT id, nid, ord FROM cards ORDER BY id"
        ).fetchall()
    finally:
        connection.close()
    return notes, cards


def test_exported_deck_contains_submitted_cards(client: TestClient):
    response = export_deck(client, CARDS)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/octet-stream"

    with tempfile.TemporaryDirectory() as directory:
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            notes, cards = read_notes_and_cards(archive, Path(directory))

    pairs = [tuple(flds.split("\x1f")) for _, flds in notes]
    assert pairs == [(card["q"], card["a"]) for card in CARDS]
    # Every submitted note has exactly one card, linked to a real note.
    assert len(cards) == len(CARDS)
    assert {note_id for note_id, _ in notes} == {nid for _, nid, _ in cards}
    assert {ord_ for _, _, ord_ in cards} == {0}


def test_exported_deck_keeps_unicode_values(client: TestClient):
    cards = [{"q": "日本語の質問", "a": "Ответ на русском — naïve café"}]
    response = export_deck(client, cards, title="Unicode Deck")
    assert response.status_code == 200

    with tempfile.TemporaryDirectory() as directory:
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            notes, card_rows = read_notes_and_cards(archive, Path(directory))

    assert len(notes) == len(card_rows) == 1
    assert notes[0][1].split("\x1f") == ["日本語の質問", "Ответ на русском — naïve café"]


def test_empty_flashcard_list_is_client_error(client: TestClient):
    response = export_deck(client, [], title="Empty Deck")
    assert response.status_code == 400
    assert response.json()["detail"] == "No flashcards to export"
