"""Tests for Groq rate-limit retry logic, retry-after parsing, concurrency control, and token budgets."""

import asyncio
import json
import logging

import httpx
import pytest
from groq import BadRequestError, RateLimitError

from app.config import Settings
from app.errors import GroqAPIError
from app.services.groq_client import (
    GroqLLMClient,
    extract_json_object,
    extract_rate_limit_info,
    parse_duration_seconds,
)


def _make_rate_limit_error(
    message: str = "Rate limit reached on output tokens per minute (OTPM).",
    headers: dict | None = None,
) -> RateLimitError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(status_code=429, headers=headers or {}, request=req)
    return RateLimitError(message, response=resp, body={"error": {"message": message}})


def _make_completion(content_dict: dict):
    class _Msg:
        def __init__(self, c):
            self.content = json.dumps(c)

    class _Choice:
        def __init__(self, c):
            self.message = _Msg(c)
            self.finish_reason = "stop"

    class _Resp:
        def __init__(self, c):
            self.choices = [_Choice(c)]

    return _Resp(content_dict)


def test_parse_duration_seconds_handles_formats():
    assert parse_duration_seconds("15") == 15.0
    assert parse_duration_seconds("12.5") == 12.5
    assert parse_duration_seconds("500ms") == pytest.approx(0.5)
    assert parse_duration_seconds("18.25s") == pytest.approx(18.25)
    assert parse_duration_seconds("1m5.5s") == pytest.approx(65.5)
    assert parse_duration_seconds("") is None
    assert parse_duration_seconds(None) is None


def test_extract_rate_limit_info_reads_headers_and_body():
    err_hdr = _make_rate_limit_error(headers={"Retry-After": "14.5"})
    wait, reason = extract_rate_limit_info(err_hdr)
    assert wait == pytest.approx(14.5)
    assert "output tokens per minute" in reason

    err_reset = _make_rate_limit_error(headers={"x-ratelimit-reset-tokens": "1m2s"})
    wait2, _ = extract_rate_limit_info(err_reset)
    assert wait2 == pytest.approx(62.0)

    err_body = _make_rate_limit_error(
        message="Rate limit reached on TPM. Please try again in 21.4s."
    )
    wait3, _ = extract_rate_limit_info(err_body)
    assert wait3 == pytest.approx(21.4)


def test_settings_default_token_budgets_in_target_range():
    cfg = Settings(groq_api_key="gsk_test_key")
    assert 300 <= cfg.llm_max_output_tokens <= 400
    assert cfg.stage_max_tokens("agent") == cfg.llm_max_output_tokens
    assert cfg.stage_max_tokens("planner") == cfg.llm_max_output_tokens
    assert cfg.stage_max_tokens("reflection") == cfg.llm_max_output_tokens
    assert cfg.stage_max_tokens("gap_analysis") == cfg.llm_max_output_tokens
    assert cfg.llm_max_concurrency == 1


@pytest.mark.asyncio
async def test_groq_client_retries_429_respecting_retry_after_and_logs(monkeypatch, caplog):
    sleep_calls = []

    async def fake_sleep(seconds):
        sleep_calls.append(seconds)

    monkeypatch.setattr("app.services.groq_client.asyncio.sleep", fake_sleep)

    attempts = {"count": 0}

    class FakeCompletions:
        async def create(self, **_kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise _make_rate_limit_error(
                    "Rate limit reached on output tokens per minute.",
                    headers={"retry-after": "12"},
                )
            return _make_completion({"ok": True})

    class FakeAsyncGroq:
        def __init__(self):
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    cfg = Settings(
        groq_api_key="gsk_test_key",
        llm_max_retries=3,
        llm_retry_base_delay_seconds=4.0,
        llm_min_request_interval_seconds=0.0,
    )
    notices = []
    client = GroqLLMClient(cfg, on_rate_limit=notices.append)
    client._client = FakeAsyncGroq()

    with caplog.at_level(logging.WARNING):
        result = await client.complete_json("sys", "user")

    assert result == {"ok": True}
    assert attempts["count"] == 2
    # Must wait at least retry-after (12s) + 0.5s buffer, never retry immediately
    assert any(s >= 12.5 for s in sleep_calls)
    assert any("HTTP 429" in rec.message and "retry_after=12.00s" in rec.message for rec in caplog.records)
    assert len(notices) == 1


@pytest.mark.asyncio
async def test_groq_client_exponential_backoff_without_retry_after_and_exhaustion(monkeypatch):
    fake_now = {"t": 100.0}
    sleep_calls = []

    async def fake_sleep(seconds):
        sleep_calls.append(seconds)
        fake_now["t"] += seconds

    monkeypatch.setattr("app.services.groq_client.asyncio.sleep", fake_sleep)
    monkeypatch.setattr("app.services.groq_client.time.monotonic", lambda: fake_now["t"])

    class Always429Completions:
        async def create(self, **_kwargs):
            raise _make_rate_limit_error("Rate limit reached on OTPM.")

    class FakeAsyncGroq:
        def __init__(self):
            self.chat = type("Chat", (), {"completions": Always429Completions()})()

    cfg = Settings(
        groq_api_key="gsk_test_key",
        llm_max_retries=3,
        llm_retry_base_delay_seconds=5.0,
        llm_retry_max_delay_seconds=30.0,
        llm_min_rate_limit_wait_seconds=5.0,
        llm_min_request_interval_seconds=0.0,
    )
    client = GroqLLMClient(cfg)
    client._client = FakeAsyncGroq()

    with pytest.raises(GroqAPIError) as exc_info:
        await client.complete_json("sys", "user")

    assert "HTTP 429" in exc_info.value.message
    assert "4 attempts" in exc_info.value.message
    # Verify 3 retry sleeps with exponential progression (~5s, ~10s, ~20s)
    assert len(sleep_calls) >= 3
    assert sleep_calls[0] >= 5.0
    assert sleep_calls[1] >= 10.0
    assert sleep_calls[2] >= 20.0


@pytest.mark.asyncio
async def test_groq_client_serializes_concurrent_requests(monkeypatch):
    in_flight = 0
    max_observed = 0

    class SlowCompletions:
        async def create(self, **_kwargs):
            nonlocal in_flight, max_observed
            in_flight += 1
            max_observed = max(max_observed, in_flight)
            await asyncio.sleep(0.02)
            in_flight -= 1
            return _make_completion({"status": "ok"})

    class FakeAsyncGroq:
        def __init__(self):
            self.chat = type("Chat", (), {"completions": SlowCompletions()})()

    cfg = Settings(
        groq_api_key="gsk_test_key",
        llm_max_concurrency=1,
        llm_min_request_interval_seconds=0.0,
    )
    client = GroqLLMClient(cfg)
    client._client = FakeAsyncGroq()

    results = await asyncio.gather(
        client.complete_json("s1", "u1"),
        client.complete_json("s2", "u2"),
        client.complete_json("s3", "u3"),
        client.complete_json("s4", "u4"),
    )

    assert len(results) == 4
    assert max_observed == 1


def test_extract_json_handles_fences_explanatory_text_and_rejects_empty_or_unclosed_think():
    fenced = 'Sure, here is the output:\n```json\n{"title": "Study", "count": 3}\n```\nHope this helps {note}.'
    assert extract_json_object(fenced) == {"title": "Study", "count": 3}

    prose_wrapped = 'Analysis complete. {"objective": "Test", "ok": true} Additional context {not_json}.'
    assert extract_json_object(prose_wrapped) == {"objective": "Test", "ok": True}

    unclosed_fence = '```json\n{"partial_but_valid": true}'
    assert extract_json_object(unclosed_fence) == {"partial_but_valid": True}

    with pytest.raises(GroqAPIError, match="empty response"):
        extract_json_object("   ")

    with pytest.raises(GroqAPIError, match="empty response"):
        extract_json_object("<think>Reasoning that hit max_tokens before closing")

    with pytest.raises(GroqAPIError, match="did not contain a valid JSON object"):
        extract_json_object("Here is a plain-text explanation with no JSON at all.")


@pytest.mark.asyncio
async def test_groq_client_retries_malformed_json_and_json_validate_failed_with_corrective_prompt():
    prompts_seen = []
    attempt_num = {"n": 0}

    class RetryJsonCompletions:
        async def create(self, **kwargs):
            attempt_num["n"] += 1
            prompts_seen.append(kwargs["messages"][1]["content"])
            if attempt_num["n"] == 1:
                req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                resp = httpx.Response(status_code=400, request=req)
                raise BadRequestError(
                    "Failed to generate JSON",
                    response=resp,
                    body={
                        "error": {
                            "message": "Failed to generate JSON.",
                            "code": "json_validate_failed",
                            "failed_generation": "max completion tokens reached before generating a valid document",
                        }
                    },
                )
            if attempt_num["n"] == 2:
                # Malformed / missing required key on 2nd attempt
                msg = type("Msg", (), {"content": '{"only_one_key": true}'})()
                choice = type("Choice", (), {"message": msg, "finish_reason": "stop"})()
                return type("Resp", (), {"choices": [choice]})()
            return _make_completion({"title": "Recovered Report", "conclusion": "Done"})

    cfg = Settings(
        groq_api_key="gsk_test_key",
        llm_json_max_retries=2,
        llm_min_request_interval_seconds=0.0,
    )
    client = GroqLLMClient(cfg)
    client._client = type("FakeAsyncGroq", (), {"chat": type("Chat", (), {"completions": RetryJsonCompletions()})()})()

    result = await client.complete_json(
        "sys",
        "original user prompt",
        required_keys=["title", "conclusion"],
        stage_name="report_synthesis",
    )

    assert result == {"title": "Recovered Report", "conclusion": "Done"}
    assert attempt_num["n"] == 3
    assert "CORRECTION REQUIRED" in prompts_seen[1]
    assert "CORRECTION REQUIRED" in prompts_seen[2]


@pytest.mark.asyncio
async def test_groq_client_handles_unsupported_reasoning_effort_preserving_json_mode():
    seen_kwargs = []

    class FallbackReasoningCompletions:
        async def create(self, **kwargs):
            seen_kwargs.append(kwargs)
            if "reasoning_effort" in kwargs:
                req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                resp = httpx.Response(status_code=400, request=req)
                raise BadRequestError(
                    "Unsupported parameter: reasoning_effort",
                    response=resp,
                    body={"error": {"message": "Unsupported parameter: reasoning_effort"}},
                )
            return _make_completion({"ok": True})

    cfg = Settings(
        groq_api_key="gsk_test_key",
        llm_reasoning_effort="none",
        llm_min_request_interval_seconds=0.0,
    )
    client = GroqLLMClient(cfg)
    client._client = type("FakeAsyncGroq", (), {"chat": type("Chat", (), {"completions": FallbackReasoningCompletions()})()})()

    res = await client.complete_json("sys", "usr")
    assert res == {"ok": True}
    assert len(seen_kwargs) == 2
    assert seen_kwargs[1]["response_format"] == {"type": "json_object"}
    assert "reasoning_effort" not in seen_kwargs[1]
