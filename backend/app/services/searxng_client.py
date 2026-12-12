"""SearXNG search integration, page extraction, and URL deduplication."""

import asyncio
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup

from app.config import Settings, get_settings
from app.errors import SearXNGConnectionError


_TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "ref",
}


def normalize_url(url: str) -> str:
    """Normalize URLs by stripping fragments, trailing slashes, and tracking parameters."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/") or "/"
    filtered_query = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=False) if k.lower() not in _TRACKING_PARAMS
    ]
    query_str = urlencode(sorted(filtered_query))
    return urlunparse((scheme, netloc, path, "", query_str, ""))


def extract_domain(url: str) -> str:
    """Extract clean hostname from a URL."""
    netloc = urlparse(url).netloc.lower()
    return netloc[4:] if netloc.startswith("www.") else netloc


def _clean_html_text(html: str, max_chars: int = 3500) -> Tuple[str, str, str]:
    """Extract readable text, optional author, and optional date from HTML."""
    soup = BeautifulSoup(html, "html.parser")

    author = "Unavailable"
    published_date = "n.d."

    author_meta = soup.find("meta", attrs={"name": lambda x: x and x.lower() in {"author", "citation_author"}})
    if author_meta and author_meta.get("content"):
        author = " ".join(author_meta["content"].split())[:120]

    date_meta = soup.find(
        "meta",
        attrs={
            "name": lambda x: x
            and x.lower() in {"citation_publication_date", "citation_date", "publish-date", "date"}
        },
    )
    if not date_meta:
        date_meta = soup.find("meta", attrs={"property": "article:published_time"})
    if date_meta and date_meta.get("content"):
        published_date = date_meta["content"].strip()[:32]

    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "form", "svg"]):
        tag.decompose()

    main_container = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs = [
        " ".join(p.get_text(" ", strip=True).split())
        for p in main_container.find_all(["p", "h1", "h2", "h3", "li"])
    ]
    filtered = [p for p in paragraphs if len(p) >= 25]
    combined = "\n".join(filtered) if filtered else " ".join(main_container.get_text(" ", strip=True).split())
    return combined[:max_chars].strip(), author, published_date


class SearXNGClient:
    """Async client for querying SearXNG and extracting accessible source pages."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()

    async def check_health(self) -> Tuple[bool, Optional[str]]:
        """Check whether the configured SearXNG instance responds."""
        base_url = self.settings.searxng_url.rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=5.0, follow_redirects=True) as client:
                response = await client.get(f"{base_url}/healthz")
                if response.status_code < 400:
                    return True, None
                # Fallback check on root or search endpoint if /healthz is disabled
                root_resp = await client.get(f"{base_url}/")
                if root_resp.status_code < 400:
                    return True, None
                return False, f"SearXNG returned HTTP {root_resp.status_code}"
        except httpx.HTTPError as exc:
            return False, f"Cannot reach SearXNG at {base_url}: {exc}"

    async def search(
        self,
        query: str,
        max_results: Optional[int] = None,
        categories: str = "general,science",
    ) -> List[Dict[str, Any]]:
        """Query SearXNG JSON API and return normalized search result dicts."""
        base_url = self.settings.searxng_url.rstrip("/")
        limit = max_results or self.settings.searxng_results_per_query
        params = {
            "q": query,
            "format": "json",
            "language": "en",
            "categories": categories,
        }
        headers = {
            "Accept": "application/json",
            "User-Agent": "AgenticResearchAssistant/1.0",
        }

        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                response = await client.get(f"{base_url}/search", params=params, headers=headers)
        except httpx.HTTPError as exc:
            raise SearXNGConnectionError(
                f"Failed to connect to SearXNG at {base_url}.",
                details=str(exc),
            ) from exc

        if response.status_code == 403:
            raise SearXNGConnectionError(
                "SearXNG rejected JSON API access (HTTP 403). Ensure 'json' is enabled under search.formats in searxng/settings.yml.",
                details=response.text[:300],
            )
        if response.status_code >= 400:
            raise SearXNGConnectionError(
                f"SearXNG search request failed with HTTP {response.status_code}.",
                details=response.text[:300],
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise SearXNGConnectionError(
                "SearXNG did not return valid JSON.",
                details=str(exc),
            ) from exc

        raw_results = payload.get("results", []) or []
        results: List[Dict[str, Any]] = []
        seen_urls = set()

        for item in raw_results:
            url = (item.get("url") or "").strip()
            title = " ".join((item.get("title") or "").split())
            if not url or not url.startswith(("http://", "https://")):
                continue
            norm = normalize_url(url)
            if norm in seen_urls:
                continue
            seen_urls.add(norm)

            published_date = (
                item.get("publishedDate")
                or item.get("pubdate")
                or "n.d."
            )
            if isinstance(published_date, str) and published_date.strip():
                published_date = published_date.strip()[:32]
            else:
                published_date = "n.d."

            results.append(
                {
                    "title": title or extract_domain(url),
                    "url": url,
                    "normalized_url": norm,
                    "domain": extract_domain(url),
                    "snippet": " ".join((item.get("content") or "").split()),
                    "published_date": published_date,
                    "engines": list(item.get("engines") or ([item["engine"]] if item.get("engine") else [])),
                }
            )
            if len(results) >= limit:
                break

        return results

    async def fetch_page_content(self, url: str) -> Dict[str, Any]:
        """Attempt to download and extract readable text from an external web page."""
        timeout = float(self.settings.page_fetch_timeout_seconds)
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (compatible; AgenticResearchAssistant/1.0; "
                "+https://localhost/research-assistant)"
            ),
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
        }
        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                response = await client.get(url, headers=headers)
                if response.status_code >= 400:
                    return {
                        "access_status": "inaccessible",
                        "extracted_text": "",
                        "author": "Unavailable",
                        "published_date": "n.d.",
                        "fetch_error": f"HTTP {response.status_code}",
                    }
                content_type = (response.headers.get("content-type") or "").lower()
                if "pdf" in content_type or url.lower().endswith(".pdf"):
                    return {
                        "access_status": "snippet_only",
                        "extracted_text": "",
                        "author": "Unavailable",
                        "published_date": "n.d.",
                        "fetch_error": "PDF binary content not parsed directly; using SearXNG metadata/snippet.",
                    }
                if "html" not in content_type and "text/plain" not in content_type:
                    return {
                        "access_status": "snippet_only",
                        "extracted_text": "",
                        "author": "Unavailable",
                        "published_date": "n.d.",
                        "fetch_error": f"Unsupported content type: {content_type or 'unknown'}",
                    }

                if "text/plain" in content_type:
                    text = " ".join(response.text.split())[:3500]
                    return {
                        "access_status": "extracted" if text else "snippet_only",
                        "extracted_text": text,
                        "author": "Unavailable",
                        "published_date": "n.d.",
                        "fetch_error": None,
                    }

                extracted_text, author, pub_date = _clean_html_text(response.text)
                return {
                    "access_status": "extracted" if len(extracted_text) >= 80 else "snippet_only",
                    "extracted_text": extracted_text,
                    "author": author,
                    "published_date": pub_date,
                    "fetch_error": None,
                }
        except httpx.TimeoutException:
            return {
                "access_status": "inaccessible",
                "extracted_text": "",
                "author": "Unavailable",
                "published_date": "n.d.",
                "fetch_error": "Request timed out",
            }
        except httpx.HTTPError as exc:
            return {
                "access_status": "inaccessible",
                "extracted_text": "",
                "author": "Unavailable",
                "published_date": "n.d.",
                "fetch_error": str(exc)[:180],
            }

    async def search_and_extract(
        self,
        queries: List[str],
        agent_name: str,
        max_results_per_query: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Run SearXNG queries, deduplicate URLs, and extract accessible page content concurrently."""
        collected_by_norm: Dict[str, Dict[str, Any]] = {}
        logs: List[Dict[str, Any]] = []

        for query in queries:
            clean_q = query.strip()
            if not clean_q:
                continue
            try:
                items = await self.search(clean_q, max_results=max_results_per_query)
                logs.append(
                    {
                        "agent": agent_name,
                        "query": clean_q,
                        "result_count": len(items),
                        "status": "success" if items else "empty",
                        "error": None if items else "No results returned by SearXNG.",
                    }
                )
                for item in items:
                    norm = item["normalized_url"]
                    if norm not in collected_by_norm:
                        collected_by_norm[norm] = item
            except SearXNGConnectionError as exc:
                logs.append(
                    {
                        "agent": agent_name,
                        "query": clean_q,
                        "result_count": 0,
                        "status": "error",
                        "error": exc.message,
                    }
                )
                # Propagate connection error if all queries fail so workflow reports real failure
                if len(queries) == 1 or all(log["status"] == "error" for log in logs):
                    # Wait to raise until loop finishes in case another query works? No, SearXNG host is down.
                    raise

        candidates = list(collected_by_norm.values())
        if candidates:
            semaphore = asyncio.Semaphore(5)

            async def _fetch_one(candidate: Dict[str, Any]) -> Dict[str, Any]:
                async with semaphore:
                    page_data = await self.fetch_page_content(candidate["url"])
                merged = dict(candidate)
                merged["extracted_text"] = page_data["extracted_text"]
                merged["access_status"] = page_data["access_status"]
                merged["fetch_error"] = page_data["fetch_error"]
                if page_data["author"] != "Unavailable":
                    merged["author"] = page_data["author"]
                else:
                    merged["author"] = "Unavailable"
                if merged.get("published_date", "n.d.") == "n.d." and page_data["published_date"] != "n.d.":
                    merged["published_date"] = page_data["published_date"]
                merged["agent_owners"] = [agent_name]
                return merged

            enriched = await asyncio.gather(*[_fetch_one(c) for c in candidates])
        else:
            enriched = []

        return enriched, logs
