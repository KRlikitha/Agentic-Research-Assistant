"""Regression tests for Literature/Analysis token truncation, per-agent budgets, and JSON parsing resilience."""

import json

import httpx
import pytest
from groq import BadRequestError

from app.agents.research_agents import run_specialized_agent
from app.config import Settings
from app.errors import GroqAPIError
from app.services.groq_client import GroqLLMClient, extract_json_object


def _make_json_validate_failed_error(
    failed_generation: str = "max completion tokens reached before generating a valid document",
) -> BadRequestError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(status_code=400, request=req)
    return BadRequestError(
        "Failed to generate JSON. Please adjust your prompt.",
        response=resp,
        body={
            "error": {
                "message": "Failed to generate JSON. Please adjust your prompt.",
                "type": "invalid_request_error",
                "code": "json_validate_failed",
                "failed_generation": failed_generation,
            }
        },
    )


def _make_raw_completion(content: str, finish_reason: str = "stop", completion_tokens: int = 120):
    msg = type("Msg", (), {"content": content})()
    choice = type("Choice", (), {"message": msg, "finish_reason": finish_reason})()
    usage = type("Usage", (), {"completion_tokens": completion_tokens})()
    return type("Resp", (), {"choices": [choice], "usage": usage})()


def _sample_sources(count: int = 5):
    return [
        {
            "title": f"Academic Study {i}",
            "url": f"https://example.edu/paper/{i}?utm_source=scholar&campaign=long_query_param_{i}",
            "domain": "example.edu",
            "snippet": f"Snippet describing findings and benchmarks for study {i}.",
            "extracted_text": (
                f"Detailed extracted text for study {i} covering benchmarks, latency trade-offs, "
                f"evaluation metrics, and limitations across datasets. " * 10
            ),
            "published_date": f"2024-0{min(i, 9)}-15",
            "author": f"Author {i}",
            "access_status": "extracted",
            "agent_owners": ["literature", "analysis"],
        }
        for i in range(1, count + 1)
    ]


class _FakeSearXNG:
    def __init__(self, sources):
        self._sources = sources

    async def search_and_extract(self, queries, agent_name, max_results_per_query=None):
        return self._sources, [
            {"agent": agent_name, "query": q, "result_count": len(self._sources), "status": "success", "error": None}
            for q in queries
        ]


def test_per_agent_token_budgets_and_overrides():
    cfg = Settings(groq_api_key="gsk_test_key")
    assert cfg.stage_max_tokens("agent") == 350
    assert cfg.stage_max_tokens("agent_background") == 350
    assert cfg.stage_max_tokens("agent_technical") == 350
    assert cfg.stage_max_tokens("agent_literature") == 450
    assert cfg.stage_max_tokens("agent_analysis") == 450
    assert cfg.stage_max_tokens("planner") == 350
    assert cfg.stage_max_tokens("reflection") == 350
    assert cfg.stage_max_tokens("gap_analysis") == 350
    assert cfg.stage_max_tokens("synthesis") == 600
    assert cfg.stage_max_tokens("ieee") == 850

    custom = Settings(
        groq_api_key="gsk_test_key",
        llm_agent_max_tokens=320,
        llm_agent_literature_max_tokens=500,
        llm_agent_analysis_max_tokens=480,
    )
    assert custom.stage_max_tokens("agent_background") == 320
    assert custom.stage_max_tokens("agent_technical") == 320
    assert custom.stage_max_tokens("agent_literature") == 500
    assert custom.stage_max_tokens("agent_analysis") == 480


def test_extract_json_handles_valid_bom_fenced_and_rejects_truncated_safely():
    assert extract_json_object('\ufeff  {"summary": "Valid", "key_findings": []}  ') == {
        "summary": "Valid",
        "key_findings": [],
    }
    assert extract_json_object('```JSON\n{"a": 1, "b": "ok"}\n```') == {"a": 1, "b": "ok"}
    assert extract_json_object('```\n{"a": 2}\n```') == {"a": 2}
    assert extract_json_object('```json\n{"complete": true}') == {"complete": True}

    with pytest.raises(GroqAPIError) as exc1:
        extract_json_object('{"summary": "Cut off mid-sentence", "key_findings": ["finding 1"')
    assert "truncated JSON" in (exc1.value.details or "")

    with pytest.raises(GroqAPIError) as exc2:
        extract_json_object('```json\n{"summary": "Truncated inside fence"')
    assert "truncated JSON" in (exc2.value.details or "")

    with pytest.raises(GroqAPIError, match="did not contain a valid JSON object"):
        extract_json_object('["not", "an", "object"]')


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_key", ["literature", "analysis"])
async def test_literature_and_analysis_agents_retry_on_truncation_with_shorter_prompt_and_higher_budget(agent_key):
    sources = _sample_sources(5)
    calls = []

    class TruncatingThenValidCompletions:
        async def create(self, **kwargs):
            calls.append(
                {
                    "max_tokens": kwargs["max_tokens"],
                    "system": kwargs["messages"][0]["content"],
                    "user": kwargs["messages"][1]["content"],
                }
            )
            if len(calls) == 1:
                raise _make_json_validate_failed_error()
            payload = {
                "summary": f"Concise {agent_key} synthesis grounded in retrieved studies.",
                "key_findings": [
                    "Study 1 introduces core baseline.",
                    "Study 2 improves benchmark accuracy.",
                ],
                "cited_source_ids": [1, 3, 99],  # 99 is out of range and must be filtered
            }
            return _make_raw_completion(json.dumps(payload), finish_reason="stop", completion_tokens=95)

    cfg = Settings(
        groq_api_key="gsk_test_key",
        llm_json_max_retries=2,
        llm_min_request_interval_seconds=0.0,
        llm_truncation_retry_step_tokens=150,
        llm_truncation_retry_max_tokens=650,
    )
    client = GroqLLMClient(cfg)
    client._client = type(
        "FakeAsyncGroq",
        (),
        {"chat": type("Chat", (), {"completions": TruncatingThenValidCompletions()})()},
    )()

    output, returned_sources, _ = await run_specialized_agent(
        agent_key=agent_key,
        main_query="Retrieval-Augmented Generation evaluation",
        subtasks=["Survey recent papers", "Compare trade-offs"],
        search_queries=["RAG benchmarks"],
        existing_findings="Initial overview note. " * 20,
        llm=client,
        searxng=_FakeSearXNG(sources),
    )

    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 450
    assert calls[1]["max_tokens"] == 600
    assert len(calls[1]["user"]) < len(calls[0]["user"])
    assert "CORRECTION REQUIRED" in calls[1]["user"]
    assert "utm_source=" not in calls[0]["user"]
    assert "cited_source_ids" in calls[0]["system"]

    assert output["status"] == "completed"
    assert output["error"] is None
    assert len(output["key_findings"]) == 2
    assert output["cited_urls"] == [sources[0]["url"], sources[2]["url"]]
    assert len(returned_sources) == 5


@pytest.mark.asyncio
async def test_analysis_agent_reports_failure_honestly_when_truncation_persists():
    sources = _sample_sources(3)
    attempts = {"count": 0}

    class AlwaysTruncatedCompletions:
        async def create(self, **_kwargs):
            attempts["count"] += 1
            raise _make_json_validate_failed_error()

    cfg = Settings(
        groq_api_key="gsk_test_key",
        llm_json_max_retries=2,
        llm_min_request_interval_seconds=0.0,
    )
    client = GroqLLMClient(cfg)
    client._client = type(
        "FakeAsyncGroq",
        (),
        {"chat": type("Chat", (), {"completions": AlwaysTruncatedCompletions()})()},
    )()

    output, returned_sources, _ = await run_specialized_agent(
        agent_key="analysis",
        main_query="RAG trade-offs",
        subtasks=["Analyze limitations"],
        search_queries=["RAG limitations"],
        existing_findings="",
        llm=client,
        searxng=_FakeSearXNG(sources),
    )

    assert attempts["count"] == 3
    assert output["status"] == "failed"
    assert output["key_findings"] == []
    assert "max completion tokens" in output["error"].lower()
    assert len(returned_sources) == 3


@pytest.mark.asyncio
async def test_groq_client_preserves_finish_reason_length_on_truncated_json_and_caps_at_otpm(monkeypatch):
    async def fake_sleep(_seconds):
        return None

    monkeypatch.setattr("app.services.groq_client.asyncio.sleep", fake_sleep)
    calls = []

    class LengthCutCompletions:
        async def create(self, **kwargs):
            calls.append(
                {
                    "max_tokens": kwargs["max_tokens"],
                    "user": kwargs["messages"][1]["content"],
                }
            )
            if len(calls) == 1:
                return _make_raw_completion(
                    '{"summary": "Incomplete output cut at token cap',
                    finish_reason="length",
                    completion_tokens=450,
                )
            return _make_raw_completion(
                '{"summary": "Recovered concise summary.", "key_findings": ["Fact 1"]}',
                finish_reason="stop",
                completion_tokens=80,
            )

    cfg = Settings(
        groq_api_key="gsk_test_key",
        llm_json_max_retries=1,
        llm_min_request_interval_seconds=0.0,
        llm_truncation_retry_step_tokens=200,
        llm_truncation_retry_max_tokens=700,
    )
    client = GroqLLMClient(cfg)
    client._detected_otpm_limit = 550
    client._client = type(
        "FakeAsyncGroq",
        (),
        {"chat": type("Chat", (), {"completions": LengthCutCompletions()})()},
    )()

    long_prompt = "Context line with detailed findings.\n" * 60
    result = await client.complete_json(
        "sys",
        long_prompt,
        max_tokens=450,
        required_keys=["summary", "key_findings"],
        stage_name="agent_literature",
    )

    assert result["summary"] == "Recovered concise summary."
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 450
    # Capped to detected OTPM limit (550) rather than full 450 + 200 = 650
    assert calls[1]["max_tokens"] == 550
    assert len(calls[1]["user"]) < len(calls[0]["user"])


@pytest.mark.asyncio
async def test_non_truncation_validation_error_keeps_token_budget_unchanged():
    calls = []

    class MissingKeyCompletions:
        async def create(self, **kwargs):
            calls.append(kwargs["max_tokens"])
            if len(calls) == 1:
                return _make_raw_completion('{"summary": "Only summary"}', finish_reason="stop")
            return _make_raw_completion(
                '{"summary": "Summary", "key_findings": ["Finding 1"]}',
                finish_reason="stop",
            )

    cfg = Settings(
        groq_api_key="gsk_test_key",
        llm_json_max_retries=1,
        llm_min_request_interval_seconds=0.0,
    )
    client = GroqLLMClient(cfg)
    client._client = type(
        "FakeAsyncGroq",
        (),
        {"chat": type("Chat", (), {"completions": MissingKeyCompletions()})()},
    )()

    result = await client.complete_json(
        "sys",
        "usr",
        max_tokens=450,
        required_keys=["summary", "key_findings"],
        stage_name="agent_analysis",
    )

    assert result["key_findings"] == ["Finding 1"]
    assert calls == [450, 450]
