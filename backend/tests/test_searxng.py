"""Tests for SearXNG client, URL normalization, HTML extraction, and error handling."""

import httpx
import pytest

from app.config import Settings
from app.errors import SearXNGConnectionError
from app.services.searxng_client import SearXNGClient, _clean_html_text, normalize_url


def test_normalize_url_removes_tracking_and_trailing_slash():
    u1 = "https://www.Example.org/paper/123/?utm_source=x&b=2&a=1#section"
    u2 = "https://example.org/paper/123?a=1&b=2"
    assert normalize_url(u1) == normalize_url(u2)


def test_clean_html_text_extracts_body_and_metadata():
    html = """
    <html>
      <head>
        <meta name="author" content="Dr. Ada Lovelace" />
        <meta name="citation_publication_date" content="2025-03-15" />
      </head>
      <body>
        <nav>Menu Home About</nav>
        <article>
          <h1>Analytical Engine Research</h1>
          <p>This peer-reviewed article examines symbolic computation architectures in detail.</p>
          <p>Experimental evaluations demonstrate reproducible latency reductions across benchmarks.</p>
        </article>
        <script>console.log('ignored');</script>
      </body>
    </html>
    """
    text, author, pub_date = _clean_html_text(html)
    assert author == "Dr. Ada Lovelace"
    assert pub_date == "2025-03-15"
    assert "symbolic computation architectures" in text
    assert "console.log" not in text
    assert "Menu Home About" not in text


@pytest.mark.asyncio
async def test_searxng_search_parses_and_deduplicates(monkeypatch):
    sample_json = {
        "results": [
            {
                "title": "Paper One",
                "url": "https://arxiv.org/abs/2405.001?utm_source=feed",
                "content": "First snippet",
                "publishedDate": "2025-01-01",
                "engines": ["arxiv"],
            },
            {
                "title": "Paper One Duplicate",
                "url": "https://www.arxiv.org/abs/2405.001/",
                "content": "Duplicate snippet",
                "engines": ["google"],
            },
            {
                "title": "Paper Two",
                "url": "https://ieee.org/document/9999",
                "content": "Second snippet",
                "engines": ["google scholar"],
            },
        ]
    }

    class MockResponse:
        status_code = 200
        text = ""

        def json(self):
            return sample_json

    class MockAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, *_args, **_kwargs):
            return MockResponse()

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    client = SearXNGClient(Settings(searxng_url="http://localhost:8080"))
    results = await client.search("multi-agent systems")
    assert len(results) == 2
    assert results[0]["title"] == "Paper One"
    assert results[1]["domain"] == "ieee.org"


@pytest.mark.asyncio
async def test_searxng_search_raises_on_403_json_disabled(monkeypatch):
    class MockResponse:
        status_code = 403
        text = "Forbidden"

    class MockAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, *_args, **_kwargs):
            return MockResponse()

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    client = SearXNGClient(Settings(searxng_url="http://localhost:8080"))
    with pytest.raises(SearXNGConnectionError):
        await client.search("test query")
