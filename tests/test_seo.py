from xml.etree import ElementTree


def test_localized_pages(client):
    root = "https://podmemory.agentspore.com/"
    assert "Sitemap: " + root + "sitemap.xml" in client.get("/robots.txt").text
    xml = ElementTree.fromstring(client.get("/sitemap.xml").content)
    assert [n.text for n in xml.findall("./{*}url/{*}loc")] == [
        root,
        root + "?lang=ru",
        root + "?lang=zh",
    ]
    for lang in ("en", "ru", "zh"):
        html = client.get("/?lang=" + lang + "&src=untrusted").text
        url = root if lang == "en" else root + "?lang=" + lang
        assert f'<html lang="{lang}">' in html
        assert html.count("hreflang=") == 4
        assert f'rel="canonical" href="{url}"' in html
        assert "untrusted" not in html and html.count("<h1 ") == 1
    assert "noindex" in client.get("/docs").headers["x-robots-tag"]
