"""Public entry points only. No user-provided strings in search metadata."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, PlainTextResponse, Response

router = APIRouter()
ROOT = "https://podmemory.agentspore.com/"
PAGES = {"en": ROOT, "ru": ROOT + "?lang=ru", "zh": ROOT + "?lang=zh"}
TITLES = {
    "en": "Video summaries and flashcards for Anki | PodMemory",
    "ru": "Конспекты видео и карточки для Anki | PodMemory",
    "zh": "视频摘要和 Anki 学习卡片 | PodMemory",
}
DESCRIPTIONS = {
    "en": "Turn a video, article or book into a short summary and flashcards you can review.",
    "ru": "Добавьте видео, статью или книгу. Получите краткий конспект и карточки для повторения.",
    "zh": "将视频、文章或书籍变成摘要和复习卡片。",
}
HEADINGS = {
    "en": "Video to<br><mark>flashcards.</mark>",
    "ru": "Из видео<br>в <mark>карточки.</mark>",
    "zh": "视频转为<br><mark>学习卡片。</mark>",
}


@router.get("/robots.txt", include_in_schema=False)
def robots() -> PlainTextResponse:
    return PlainTextResponse(
        f"User-agent: *\nAllow: /\nDisallow: /api/\nSitemap: {ROOT}sitemap.xml\n"
    )


@router.get("/sitemap.xml", include_in_schema=False)
def sitemap() -> Response:
    urls = "".join(f"<url><loc>{url}</loc></url>" for url in PAGES.values())
    return Response(
        f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>',
        media_type="application/xml",
    )


@router.get("/", response_class=HTMLResponse)
def home(lang: str = "en") -> str:
    code = lang if lang in PAGES else "en"
    url = PAGES[code]
    links = "".join(
        f'<link rel="alternate" hreflang="{key}" href="{href}">'
        for key, href in (PAGES | {"x-default": ROOT}).items()
    )
    template = (Path(__file__).parents[1] / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    page = template.replace('<html lang="en">', f'<html lang="{code}">', 1)
    page = page.replace(TITLES["en"], TITLES[code], 1).replace(
        DESCRIPTIONS["en"], DESCRIPTIONS[code], 2
    )
    page = page.replace(HEADINGS["en"], HEADINGS[code], 1)
    return page.replace(
        "</head>",
        f'{links}<link rel="canonical" href="{url}"><meta property="og:url" content="{url}"><meta property="og:title" content="{TITLES[code]}"><meta property="og:description" content="{DESCRIPTIONS[code]}"></head>',
        1,
    )
