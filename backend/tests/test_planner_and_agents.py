"""Tests for Research Planner, 4 Specialized Agents, and Groq client parsing."""

import pytest

from app.agents.planner import generate_research_plan
from app.agents.research_agents import run_specialized_agent
from app.config import Settings
from app.errors import MissingAPIKeyError
from app.services.groq_client import GroqLLMClient, extract_json_object, strip_thinking_tags


class FakeLLM:
    def __init__(self, payload):
        self.payload = payload

    async def complete_json(self, **_kwargs):
        return self.payload


class FakeSearXNG:
    def __init__(self, sources, logs):
        self._sources = sources
        self._logs = logs

    async def search_and_extract(self, queries, agent_name, max_results_per_query=None):
        return self._sources, self._logs


def test_strip_thinking_and_extract_json():
    raw = '<think>internal reasoning</think>\n```json\n{"status": "ok", "count": 2}\n```'
    assert strip_thinking_tags(raw).startswith("```json")
    parsed = extract_json_object(raw)
    assert parsed == {"status": "ok", "count": 2}


@pytest.mark.asyncio
async def test_groq_client_raises_on_missing_key():
    client = GroqLLMClient(Settings(groq_api_key="your_groq_api_key_here"))
    with pytest.raises(MissingAPIKeyError):
        await client.complete_json("sys", "user")


@pytest.mark.asyncio
async def test_research_planner_assigns_all_four_agents():
    fake_llm = FakeLLM(
        {
            "objective": "Investigate federated learning privacy",
            "key_themes": ["Differential Privacy", "Secure Aggregation"],
            "assignments": [
                {
                    "agent": "background",
                    "subtasks": ["Define federated learning"],
                    "search_queries": ["federated learning overview"],
                },
                {
                    "agent": "literature",
                    "subtasks": ["Survey privacy papers"],
                    "search_queries": ["federated learning privacy survey"],
                },
                # Deliberately omit technical & analysis to test fallback completeness
            ],
        }
    )

    plan = await generate_research_plan("Federated learning privacy", fake_llm)
    assert plan["objective"] == "Investigate federated learning privacy"
    assert len(plan["assignments"]) == 4
    agents = {item["agent"]: item for item in plan["assignments"]}
    assert set(agents.keys()) == {"background", "literature", "technical", "analysis"}
    assert all(len(a["subtasks"]) > 0 and len(a["search_queries"]) > 0 for a in agents.values())


@pytest.mark.asyncio
async def test_specialized_agent_filters_hallucinated_urls():
    sources = [
        {
            "title": "Real Source",
            "url": "https://arxiv.org/abs/2401.00001",
            "domain": "arxiv.org",
            "snippet": "Real snippet",
            "extracted_text": "Detailed real extracted findings on neural architecture.",
            "published_date": "2024-01-10",
            "author": "Jane Doe",
            "access_status": "extracted",
            "agent_owners": ["technical"],
        }
    ]
    logs = [{"agent": "technical", "query": "neural architecture", "result_count": 1, "status": "success", "error": None}]

    fake_llm = FakeLLM(
        {
            "summary": "Technical findings grounded in real source.",
            "key_findings": ["Finding A"],
            "cited_urls": [
                "https://arxiv.org/abs/2401.00001",
                "https://fabricated-fake-url.example/invented",
            ],
        }
    )

    output, returned_sources, returned_logs = await run_specialized_agent(
        agent_key="technical",
        main_query="Neural architecture",
        subtasks=["Analyze architecture"],
        search_queries=["neural architecture"],
        existing_findings="",
        llm=fake_llm,
        searxng=FakeSearXNG(sources, logs),
    )

    assert output["status"] == "completed"
    assert output["cited_urls"] == ["https://arxiv.org/abs/2401.00001"]
    assert len(returned_sources) == 1
    assert len(returned_logs) == 1


@pytest.mark.asyncio
async def test_specialized_agent_handles_empty_searxng_results_honestly():
    fake_llm = FakeLLM({"summary": "Should not be called", "key_findings": [], "cited_urls": []})
    logs = [{"agent": "background", "query": "obscure query", "result_count": 0, "status": "empty", "error": "No results"}]

    output, sources, _ = await run_specialized_agent(
        agent_key="background",
        main_query="Obscure topic",
        subtasks=["Define topic"],
        search_queries=["obscure query"],
        existing_findings="",
        llm=fake_llm,
        searxng=FakeSearXNG([], logs),
    )

    assert output["sources_collected_count"] == 0
    assert sources == []
    assert "No findings were fabricated" in output["summary"]
