"""Text extraction from URLs and files (articles, books, PDFs, EPUBs).

Supported sources:
- Article URL → trafilatura (any website: Habr, Medium, Wikipedia, blogs)
- PDF upload → PyMuPDF (text extraction with page structure)
- EPUB upload → ebooklib + BeautifulSoup (chapter-aware extraction)
- Plain text paste → pass-through
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass

import pymupdf
import trafilatura
from bs4 import BeautifulSoup
from ebooklib import epub
from loguru import logger

from .url_guard import run_fetch

# Fetch and extraction together.
_ARTICLE_TIMEOUT = 45

# These libraries log the address being fetched, which the visitor submitted.
for _name in ("trafilatura", "urllib3", "htmldate", "courlan", "justext"):
    logging.getLogger(_name).setLevel(logging.CRITICAL + 1)
# MuPDF prints what it could not parse, which quotes the uploaded file.
pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)


@dataclass
class ExtractedText:
    text: str
    title: str
    author: str
    source_type: str  # "article", "book", "pdf", "text"
    source_url: str
    language: str
    chapters: list[dict]  # [{"title": "Chapter 1", "text": "..."}]
    word_count: int


def _split_into_chapters(text: str) -> list[dict]:
    """Split text into chapters by common heading patterns."""
    # Patterns: "Chapter 1", "Глава 1", "# Heading", "PART I", numbered sections
    chapter_re = re.compile(
        r"^(?:"
        r"#{1,3}\s+.+|"  # Markdown headings
        r"(?:Chapter|Глава|Часть|Part)\s+[\dIVXLCDM]+[.:)?\s].*|"  # Chapter N
        r"\d+\.\s+[A-ZА-ЯЁ].{5,80}$"  # "1. Title"
        r")",
        re.MULTILINE | re.IGNORECASE,
    )

    matches = list(chapter_re.finditer(text))
    if len(matches) < 2:
        return []

    chapters = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chapter_text = text[start:end].strip()
        chapter_title = m.group(0).strip().lstrip("#").strip()
        if len(chapter_text) > 50:
            chapters.append({"title": chapter_title, "text": chapter_text})

    return chapters


async def extract_from_url(url: str) -> ExtractedText:
    """Extract article text from any URL via trafilatura."""

    def _extract():
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            raise ValueError("Failed to fetch URL. Check the link and try again.")

        result = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            output_format="txt",
        )
        if not result or len(result) < 50:
            raise ValueError("Could not extract meaningful text from this URL.")

        metadata = trafilatura.extract_metadata(downloaded)
        title = metadata.title if metadata and metadata.title else ""
        author = metadata.author if metadata and metadata.author else ""

        return result, title, author

    text, title, author = await run_fetch(_extract, timeout=_ARTICLE_TIMEOUT)
    chapters = _split_into_chapters(text)
    lang = "unknown"

    logger.info("Extracted article: {} chars, {} chapters", len(text), len(chapters))

    return ExtractedText(
        text=text,
        title=title,
        author=author,
        source_type="article",
        source_url=url,
        language=lang,
        chapters=chapters,
        word_count=len(text.split()),
    )


async def extract_from_pdf(
    pdf_data: bytes, filename: str = "document.pdf"
) -> ExtractedText:
    """Extract text from PDF via PyMuPDF."""

    def _extract():
        try:
            doc = pymupdf.open(stream=pdf_data, filetype="pdf")
        except Exception as exc:
            raise ValueError("PDF is empty or could not be read.") from exc
        try:
            pages = []
            for page in doc:
                pages.append(page.get_text())
            return pages
        except Exception as exc:
            raise ValueError("PDF is empty or could not be read.") from exc
        finally:
            doc.close()

    pages = await asyncio.to_thread(_extract)
    if not pages:
        raise ValueError("PDF is empty or could not be read.")

    text = "\n\n".join(p.strip() for p in pages if p.strip())
    if len(text) < 50:
        raise ValueError(
            "PDF contains no meaningful text (might be scanned/image-only)."
        )

    chapters = _split_into_chapters(text)

    logger.info(
        "Extracted PDF: {} pages, {} chars, {} chapters",
        len(pages),
        len(text),
        len(chapters),
    )

    return ExtractedText(
        text=text,
        title=filename.replace(".pdf", ""),
        author="",
        source_type="pdf",
        source_url="",
        language="unknown",
        chapters=chapters,
        word_count=len(text.split()),
    )


def _html_to_text(html: str) -> str:
    """Convert HTML content to clean plain text."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


def _read_epub_with_fallbacks(
    epub_data: bytes,
) -> tuple[epub.EpubBook, dict[str, str | None]]:
    """Retain fallback metadata from the exact OPF selected by the locked EbookLib reader."""
    import io

    try:
        reader = epub.EpubReader(io.BytesIO(epub_data))
        book = reader.load()
        reader.process()
    except ValueError as exc:
        # The router shows ValueError text, and the parser's may quote the file.
        raise ValueError("EPUB could not be read.") from exc
    # EbookLib drops fallback attributes when constructing EpubItem objects.
    manifest = reader.container.findall(
        "{http://www.idpf.org/2007/opf}manifest/{http://www.idpf.org/2007/opf}item"
    )
    return book, {
        item.get("id"): item.get("fallback") for item in manifest if item.get("id")
    }


def _epub_document(
    idref: str | None,
    items: dict[str, epub.EpubItem],
    fallbacks: dict[str, str | None],
) -> epub.EpubItem | None:
    """Resolve at most one supported XHTML alternative per primary spine position."""
    visited = set()
    for _ in range(len(items)):
        if not idref or idref in visited:
            break
        visited.add(idref)
        item = items.get(idref)
        if item is None:
            break
        if item.media_type == "application/xhtml+xml":
            return item
        idref = fallbacks.get(idref)
    return None


def _epub_field(book: epub.EpubBook, field: str) -> str:
    values = book.get_metadata("DC", field)
    if not values or not values[0]:
        return ""
    value = values[0][0]
    return value if isinstance(value, str) else ""


def _epub_content(epub_data: bytes, filename: str) -> tuple[str, str, str, list[dict]]:
    book, fallbacks = _read_epub_with_fallbacks(epub_data)
    items = {item.get_id(): item for item in book.get_items()}

    # Metadata
    title = _epub_field(book, "title")
    author = _epub_field(book, "creator")

    # Extract chapters from spine order (the reading order)
    chapters: list[dict] = []
    full_parts: list[str] = []

    for idref, linear in book.spine:
        if linear == "no":
            continue
        item = _epub_document(idref, items, fallbacks)
        if item is None:
            continue
        html = item.get_content().decode("utf-8", errors="replace")
        text = _html_to_text(html)
        if len(text.strip()) < 30:
            continue

        # Try to extract chapter title from first heading
        soup = BeautifulSoup(html, "html.parser")
        heading = soup.find(["h1", "h2", "h3"])
        chapter_title = heading.get_text(strip=True) if heading else item.get_name()

        chapters.append({"title": chapter_title, "text": text.strip()})
        full_parts.append(text.strip())

    full_text = "\n\n".join(full_parts)
    return full_text, title or filename.replace(".epub", ""), author, chapters


async def extract_from_epub(
    epub_data: bytes, filename: str = "book.epub"
) -> ExtractedText:
    """Extract text from EPUB with chapter-level structure."""

    full_text, title, author, chapters = await asyncio.to_thread(
        _epub_content, epub_data, filename
    )

    if not full_text or len(full_text) < 50:
        raise ValueError("EPUB contains no meaningful text.")

    logger.info("Extracted EPUB: {} chars, {} chapters", len(full_text), len(chapters))

    return ExtractedText(
        text=full_text,
        title=title,
        author=author,
        source_type="book",
        source_url="",
        language="unknown",
        chapters=chapters,
        word_count=len(full_text.split()),
    )
