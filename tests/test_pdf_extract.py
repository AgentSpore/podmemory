"""Tests for ``extract_from_pdf``.

PDFs are built in memory with PyMuPDF (``pymupdf``, formerly ``fitz``);
no binary fixtures and no network access.
"""

import pymupdf
import pytest

from podmemory.services.text_extract import extract_from_pdf

# Each of these fits on a single line of the default page, so the
# extracted text must reproduce them verbatim.
PAGE_ONE = "First page introduces the main topic with clear wording."
PAGE_TWO = "Second page develops the topic with supporting details."
PAGE_THREE = "Third page concludes the topic with a final summary."


def make_pdf(pages: list[str | None]) -> bytes:
    """Build a PDF in memory, one page per entry.

    ``None`` produces a page with only a drawing and no embedded text,
    standing in for a scanned/image-only page.
    """
    doc = pymupdf.open()
    try:
        for page_text in pages:
            page = doc.new_page()
            if page_text is None:
                page.draw_rect(pymupdf.Rect(100, 100, 300, 200), fill=(0, 0, 0))
            elif page_text:
                unused = page.insert_textbox(
                    pymupdf.Rect(72, 72, 523, 770), page_text, fontsize=11
                )
                assert unused >= 0, "test page text does not fit on the page"
        return doc.tobytes()
    finally:
        doc.close()


@pytest.mark.asyncio
async def test_extracts_text_from_several_pages_in_page_order():
    result = await extract_from_pdf(make_pdf([PAGE_ONE, PAGE_TWO, PAGE_THREE]))

    assert result.text == "\n\n".join([PAGE_ONE, PAGE_TWO, PAGE_THREE])
    assert result.title == "document"
    assert result.author == ""
    assert result.source_type == "pdf"
    assert result.source_url == ""
    assert result.language == "unknown"
    assert result.word_count == len(result.text.split())
    assert result.chapters == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filename, expected_title",
    [
        ("document.pdf", "document"),
        ("My Notes.pdf", "My Notes"),
        ("notes", "notes"),
    ],
)
async def test_title_is_derived_from_filename(filename, expected_title):
    result = await extract_from_pdf(make_pdf([PAGE_ONE]), filename)
    assert result.title == expected_title


@pytest.mark.asyncio
async def test_blank_pages_are_skipped():
    result = await extract_from_pdf(make_pdf([PAGE_ONE, "", PAGE_TWO]))
    assert result.text == "\n\n".join([PAGE_ONE, PAGE_TWO])


@pytest.mark.asyncio
async def test_chapters_are_detected_in_page_order():
    chapter_one = (
        "Chapter 1: Getting Started\n"
        "This opening chapter introduces the core ideas with enough "
        "detailed explanation for readers to follow along easily."
    )
    chapter_two = (
        "Chapter 2: Next Steps\n"
        "This second chapter continues with further detailed explanation "
        "and practical examples that readers can follow along easily."
    )
    result = await extract_from_pdf(make_pdf([chapter_one, chapter_two]))

    assert [chapter["title"] for chapter in result.chapters] == [
        "Chapter 1: Getting Started",
        "Chapter 2: Next Steps",
    ]
    # Body text may wrap onto multiple lines; compare word sequences.
    normalized = [" ".join(chapter["text"].split()) for chapter in result.chapters]
    assert "opening chapter introduces the core ideas" in normalized[0]
    assert "second chapter continues with further detailed explanation" in normalized[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("pages", [[""], ["   "], [None]])
async def test_pdf_with_no_extractable_text_is_rejected(pages):
    with pytest.raises(ValueError, match="PDF contains no meaningful text"):
        await extract_from_pdf(make_pdf(pages))


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["Too short.", "x" * 49])
async def test_pdf_with_too_little_text_is_rejected(text):
    with pytest.raises(ValueError, match="PDF contains no meaningful text"):
        await extract_from_pdf(make_pdf([text]))


@pytest.mark.asyncio
async def test_pdf_with_exactly_minimum_text_is_accepted():
    result = await extract_from_pdf(make_pdf(["x" * 50]))
    assert result.text == "x" * 50
    assert result.word_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    [b"", b"this is not a pdf", b"%PDF-1.4 garbage trailing bytes"],
)
async def test_empty_and_corrupted_bytes_raise_user_facing_error(data):
    """Empty/corrupt input must surface the service's ValueError, not a
    raw PyMuPDF exception leaking out of the service."""
    with pytest.raises(ValueError, match="PDF is empty or could not be read"):
        await extract_from_pdf(data)


def test_extract_pdf_endpoint_returns_text_in_page_order(client):
    response = client.post(
        "/api/extract-pdf",
        files={"file": ("document.pdf", make_pdf([PAGE_ONE, PAGE_TWO]), "application/pdf")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["text"] == "\n\n".join([PAGE_ONE, PAGE_TWO])
    assert data["title"] == "document"
    assert data["word_count"] == len(data["text"].split())
    assert data["chapters"] == 0
    assert data["source_type"] == "pdf"


def test_extract_pdf_endpoint_corrupted_file_returns_400(client):
    response = client.post(
        "/api/extract-pdf",
        files={"file": ("broken.pdf", b"this is not a pdf", "application/pdf")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "PDF is empty or could not be read."


def test_extract_pdf_endpoint_no_text_returns_400(client):
    response = client.post(
        "/api/extract-pdf",
        files={"file": ("scan.pdf", make_pdf([None]), "application/pdf")},
    )
    assert response.status_code == 400
    assert "no meaningful text" in response.json()["detail"]
