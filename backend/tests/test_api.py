"""Tests for FastAPI REST endpoints, error handling, and IEEE editing API."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_test_app(groq_key: str = "gsk_test_valid_key_placeholder") -> TestClient:
    cfg = Settings(
        groq_api_key=groq_key,
        searxng_url="http://localhost:8080",
        cors_origins="http://localhost:5173",
    )
    app = create_app(cfg)
    return TestClient(app)


def test_health_endpoint_reports_configuration(monkeypatch):
    async def fake_health(self):
        return False, "Connection refused"

    monkeypatch.setattr("app.services.searxng_client.SearXNGClient.check_health", fake_health)
    client = _make_test_app(groq_key="your_groq_api_key_here")

    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["groq_configured"] is False
    assert data["searxng_reachable"] is False
    assert data["groq_model"] == "qwen/qwen3.8-27b"


def test_start_research_rejects_missing_api_key():
    client = _make_test_app(groq_key="your_groq_api_key_here")
    resp = client.post("/api/research", json={"query": "Agentic AI architectures in healthcare"})
    assert resp.status_code == 503
    data = resp.json()
    assert data["error"] == "missing_api_key"


def test_start_research_rejects_invalid_short_query():
    client = _make_test_app()
    resp = client.post("/api/research", json={"query": "AI"})
    assert resp.status_code == 422

    resp_one_word = client.post("/api/research", json={"query": "Artificial"})
    assert resp_one_word.status_code == 422


def test_get_nonexistent_run_returns_404():
    client = _make_test_app()
    resp = client.get("/api/research/doesnotexist")
    assert resp.status_code == 404
    assert resp.json()["error"] == "run_not_found"


def test_update_ieee_paper_preserves_citation_integrity():
    client = _make_test_app()
    manager = client.app.state.run_manager
    run_id = "run123"
    manager.runs[run_id] = {
        "run_id": run_id,
        "query": "Test research topic",
        "status": "completed",
        "current_stage": "completed",
        "iteration": 1,
        "max_iterations": 2,
        "author_details": {
            "name": "Alice",
            "department": "CS",
            "institution": "Test Univ",
            "city_country": "City, Country",
            "email": "alice@test.edu",
        },
        "created_at": "2026-12-12T00:00:00Z",
        "updated_at": "2026-12-12T00:00:00Z",
        "research_plan": None,
        "agent_outputs": {},
        "search_logs": [],
        "sources": [
            {
                "id": 1,
                "title": "Verified Paper",
                "url": "https://example.org/paper",
                "domain": "example.org",
                "snippet": "Verified content",
                "extracted_text": "Verified full text",
                "published_date": "2025-05-01",
                "author": "Dr. Smith",
                "engines": ["arxiv"],
                "agent_owners": ["literature"],
                "access_status": "extracted",
                "fetch_error": None,
            }
        ],
        "reflection": None,
        "gap_analysis": None,
        "synthesized_report": None,
        "ieee_paper": {
            "paper_title": "Original Title",
            "author_details": {
                "name": "Alice",
                "department": "CS",
                "institution": "Test Univ",
                "city_country": "City, Country",
                "email": "alice@test.edu",
            },
            "abstract": "Original abstract [1].",
            "keywords": ["AI"],
            "sections": [{"heading": f"Section {i}", "content": "Text [1]."} for i in range(1, 9)],
            "summary_table": None,
            "references": ["[1] Dr. Smith, \"Verified Paper,\" example.org. [Online]. Available: https://example.org/paper"],
            "citation_warnings": [],
        },
        "progress_events": [],
        "errors": [],
    }

    payload = {
        "paper_title": "Updated IEEE Paper Title",
        "author_details": {
            "name": "Dr. Jane Doe",
            "department": "Dept. of AI",
            "institution": "Tech Institute",
            "city_country": "New York, USA",
            "email": "jane@tech.edu",
        },
        "abstract": "Updated abstract citing [1] and invalid [99].",
        "keywords": ["Multi-Agent", "LangGraph"],
        "sections": [
            {"heading": h, "content": "Updated content grounded in [1] without [42]."}
            for h in [
                "I. Introduction",
                "II. Related Work / Literature Review",
                "III. Research Methodology",
                "IV. Technical Analysis",
                "V. Results and Discussion",
                "VI. Challenges and Limitations",
                "VII. Future Scope",
                "VIII. Conclusion",
            ]
        ],
    }

    resp = client.put(f"/api/research/{run_id}/ieee", json=payload)
    assert resp.status_code == 200
    updated = resp.json()
    assert updated["paper_title"] == "Updated IEEE Paper Title"
    assert updated["author_details"]["name"] == "Dr. Jane Doe"
    assert "[1]" in updated["abstract"]
    assert "[99]" not in updated["abstract"]
    assert "[42]" not in updated["sections"][0]["content"]
    assert len(updated["references"]) == 1


import asyncio
import httpx
import pytest


@pytest.mark.asyncio
async def test_full_rest_api_research_polling_lifecycle(monkeypatch):
    from tests.test_workflow_e2e import ScriptedLLM, ScriptedSearXNG

    monkeypatch.setattr("app.services.run_manager.GroqLLMClient", lambda _s: ScriptedLLM())
    monkeypatch.setattr("app.services.run_manager.SearXNGClient", lambda _s: ScriptedSearXNG())

    cfg = Settings(
        groq_api_key="gsk_test_valid_key",
        searxng_url="http://localhost:8080",
        cors_origins="http://localhost:5173",
    )
    app = create_app(cfg)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        start_resp = await client.post(
            "/api/research",
            json={
                "query": "Autonomous multi-agent research systems",
                "max_iterations": 2,
                "author_details": {"name": "Integration Tester"},
            },
        )
        assert start_resp.status_code == 202
        run_id = start_resp.json()["run_id"]

        final_data = None
        for _ in range(40):
            poll_resp = await client.get(f"/api/research/{run_id}")
            assert poll_resp.status_code == 200
            data = poll_resp.json()
            if data["status"] in ("completed", "failed"):
                final_data = data
                break
            await asyncio.sleep(0.05)

        assert final_data is not None
        assert final_data["status"] == "completed"
        assert len(final_data["sources"]) == 5
        assert final_data["ieee_paper"]["author_details"]["name"] == "Integration Tester"
        assert len(final_data["ieee_paper"]["sections"]) == 8

        history_resp = await client.get("/api/research")
        assert history_resp.status_code == 200
        assert any(item["run_id"] == run_id for item in history_resp.json())


@pytest.mark.parametrize(
    "origin",
    [
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ],
)
def test_cors_preflight_and_requests_allow_configured_origins(monkeypatch, origin):
    async def fake_health(self):
        return True, None

    monkeypatch.setattr("app.services.searxng_client.SearXNGClient.check_health", fake_health)
    app = create_app(Settings())
    client = TestClient(app)

    preflight = client.options(
        "/api/research",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == origin
    assert preflight.headers.get("access-control-allow-credentials") == "true"
    assert "POST" in preflight.headers.get("access-control-allow-methods", "")
    assert "content-type" in preflight.headers.get("access-control-allow-headers", "").lower()

    health_resp = client.get("/api/health", headers={"Origin": origin})
    assert health_resp.status_code == 200
    assert health_resp.headers.get("access-control-allow-origin") == origin
    assert health_resp.headers.get("access-control-allow-credentials") == "true"
