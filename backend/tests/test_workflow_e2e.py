"""End-to-end LangGraph workflow execution test with iterative reflection & gap loop."""

import pytest

from app.agents.ieee_formatter import REQUIRED_IEEE_HEADINGS
from app.graph.workflow import build_research_workflow


class ScriptedLLM:
    """Deterministic async LLM stub simulating Qwen3.8-27B responses across LangGraph stages."""

    def __init__(self):
        self.calls = []

    async def complete_json(self, system_prompt: str, user_prompt: str, **_kwargs):
        self.calls.append(system_prompt[:60])

        if "Research Planner" in system_prompt:
            return {
                "objective": "Evaluate autonomous multi-agent research architectures",
                "key_themes": ["Planning", "Web Retrieval", "Reflection"],
                "assignments": [
                    {"agent": "background", "subtasks": ["Define agentic research"], "search_queries": ["agentic research overview"]},
                    {"agent": "literature", "subtasks": ["Survey multi-agent papers"], "search_queries": ["multi agent research survey"]},
                    {"agent": "technical", "subtasks": ["Examine LangGraph cyclic state"], "search_queries": ["langgraph multi agent workflow"]},
                    {"agent": "analysis", "subtasks": ["Assess challenges"], "search_queries": ["multi agent llm limitations"]},
                ],
            }

        if "Background Research Agent" in system_prompt or "Literature Research Agent" in system_prompt or "Technical Research Agent" in system_prompt or "Analysis Agent" in system_prompt:
            return {
                "summary": "Agent synthesis based strictly on retrieved sources.",
                "key_findings": ["Verified evidence point"],
                "cited_urls": [],
            }

        if "Reflection Module" in system_prompt:
            # Trigger additional research on first reflection pass (<=4 sources), pass on second
            if "Total Deduplicated Sources Retrieved: 4" in user_prompt:
                return {
                    "completeness_score": 60,
                    "overall_assessment": "Need deeper comparative benchmarks.",
                    "weak_or_incomplete_findings": ["Benchmark comparisons lacking"],
                    "repetitive_information": [],
                    "contradictions": [],
                    "requires_additional_research": True,
                }
            return {
                "completeness_score": 88,
                "overall_assessment": "Comprehensive coverage achieved.",
                "weak_or_incomplete_findings": [],
                "repetitive_information": [],
                "contradictions": [],
                "requires_additional_research": False,
            }

        if "Gap Analysis Module" in system_prompt:
            if "Current Iteration: 1 of 2" in user_prompt:
                return {
                    "missing_aspects": ["Quantitative evaluation metrics"],
                    "insufficient_subtasks": ["Benchmark analysis"],
                    "follow_up_queries": {
                        "background": [],
                        "literature": [],
                        "technical": [],
                        "analysis": ["agentic research evaluation benchmark"],
                    },
                    "should_continue": True,
                    "decision_reason": "Looping to gather quantitative evaluation metrics.",
                }
            return {
                "missing_aspects": [],
                "insufficient_subtasks": [],
                "follow_up_queries": {},
                "should_continue": False,
                "decision_reason": "Coverage sufficient.",
            }

        if "Report Synthesis Module" in system_prompt:
            return {
                "title": "Autonomous Multi-Agent Research Synthesis",
                "executive_summary": "Synthesized overview [1], [2], [3], [4], [5].",
                "introduction": "Introduction [1].",
                "literature_overview": "Literature review [2].",
                "technical_findings": "Technical architecture [3].",
                "comparative_analysis": "Analysis and benchmarks [4], [5].",
                "challenges_and_limitations": "Challenges [4].",
                "future_directions": "Future scope [5].",
                "conclusion": "Conclusion [1], [5].",
                "key_takeaways": ["Iterative reflection enhances source coverage [5]."],
            }

        if "IEEE Academic Paper Formatting Engine" in system_prompt:
            return {
                "paper_title": "Agentic Research Assistant: Multi-Source Knowledge Synthesis",
                "abstract": "We present an automated research pipeline [1], [3], [5].",
                "keywords": ["Agentic AI", "LangGraph", "SearXNG", "IEEE"],
                "sections": [
                    {"heading": h, "content": f"Academic section {h} referencing [1], [2], [3], [4], [5]."}
                    for h in REQUIRED_IEEE_HEADINGS
                ],
            }

        raise AssertionError(f"Unexpected prompt: {system_prompt[:120]}")


class ScriptedSearXNG:
    async def search_and_extract(self, queries, agent_name, max_results_per_query=None):
        sources = []
        logs = []
        for idx, q in enumerate(queries, start=1):
            url = f"https://example.edu/{agent_name}/{idx}/{q.replace(' ', '-')}"
            sources.append(
                {
                    "title": f"{agent_name.title()} Source: {q}",
                    "url": url,
                    "normalized_url": url,
                    "domain": "example.edu",
                    "snippet": f"Snippet for {q}",
                    "extracted_text": f"Full text evidence for {q} gathered by {agent_name}.",
                    "published_date": "2025-06-01",
                    "author": "Research Group",
                    "engines": ["arxiv"],
                    "agent_owners": [agent_name],
                    "access_status": "extracted",
                    "fetch_error": None,
                }
            )
            logs.append(
                {
                    "agent": agent_name,
                    "query": q,
                    "result_count": 1,
                    "status": "success",
                    "error": None,
                }
            )
        return sources, logs


@pytest.mark.asyncio
async def test_langgraph_workflow_runs_parallel_agents_loops_on_gaps_and_outputs_ieee():
    events = []
    workflow = build_research_workflow(
        llm_client=ScriptedLLM(),
        searxng_client=ScriptedSearXNG(),
        on_state_update=lambda upd: events.append(upd.get("current_stage")),
    )

    final_state = await workflow.ainvoke(
        {
            "run_id": "e2e001",
            "query": "Autonomous multi-agent research systems",
            "iteration": 0,
            "max_iterations": 2,
            "author_details": {"name": "Final Year Student"},
            "agent_outputs": {},
            "raw_sources": [],
            "search_logs": [],
            "progress_events": [],
            "errors": [],
        }
    )

    # Verify iterative loop occurred (iteration == 2)
    assert final_state["iteration"] == 2
    assert set(final_state["agent_outputs"].keys()) == {"background", "literature", "technical", "analysis"}

    # 4 sources from iteration 1 + 1 follow-up source for analysis in iteration 2 = 5 unique sources
    assert len(final_state["sources"]) == 5
    assert [s["id"] for s in final_state["sources"]] == [1, 2, 3, 4, 5]

    assert final_state["reflection"]["completeness_score"] == 88
    assert final_state["gap_analysis"]["should_continue"] is False
    assert final_state["synthesized_report"]["title"] == "Autonomous Multi-Agent Research Synthesis"

    ieee = final_state["ieee_paper"]
    assert len(ieee["sections"]) == 8
    assert len(ieee["references"]) == 5
    assert ieee["author_details"]["name"] == "Final Year Student"
    assert "ieee_formatting" in events


@pytest.mark.asyncio
async def test_langgraph_workflow_isolates_single_agent_failure_and_completes_ieee():
    from app.errors import GroqAPIError

    class FailingTechnicalLLM(ScriptedLLM):
        async def complete_json(self, system_prompt: str, user_prompt: str, **kwargs):
            if "Technical Research Agent" in system_prompt:
                raise GroqAPIError("Simulated HTTP 429 exhaustion for Technical agent.")
            return await super().complete_json(system_prompt=system_prompt, user_prompt=user_prompt, **kwargs)

    workflow = build_research_workflow(
        llm_client=FailingTechnicalLLM(),
        searxng_client=ScriptedSearXNG(),
    )

    final_state = await workflow.ainvoke(
        {
            "run_id": "e2e_partial_fail",
            "query": "Autonomous multi-agent research systems",
            "iteration": 0,
            "max_iterations": 1,
            "author_details": {"name": "Fault Isolation Tester"},
            "agent_outputs": {},
            "raw_sources": [],
            "search_logs": [],
            "progress_events": [],
            "errors": [],
        }
    )

    assert final_state["agent_outputs"]["technical"]["status"] == "failed"
    assert "Simulated HTTP 429 exhaustion" in final_state["agent_outputs"]["technical"]["error"]
    assert final_state["agent_outputs"]["background"]["status"] == "completed"
    assert final_state["agent_outputs"]["literature"]["status"] == "completed"
    assert final_state["agent_outputs"]["analysis"]["status"] == "completed"
    assert any("Technical Research Agent" in err for err in final_state["errors"])

    # Sources retrieved before the Technical LLM failure are still preserved, and downstream stages complete.
    assert len(final_state["sources"]) == 4
    assert final_state["reflection"]["completeness_score"] == 60
    assert final_state["synthesized_report"]["title"] == "Autonomous Multi-Agent Research Synthesis"
    assert len(final_state["ieee_paper"]["sections"]) == 8
    table_rows = {row[0]: row[-1] for row in final_state["ieee_paper"]["summary_table"]["rows"]}
    assert table_rows["Technical Research Agent"] == "Failed"
    assert table_rows["Background Research Agent"] == "Completed"


@pytest.mark.asyncio
async def test_langgraph_workflow_uses_reduced_max_tokens_and_handles_429_with_real_groq_client(monkeypatch):
    import json
    import httpx
    from groq import RateLimitError
    from app.config import Settings
    from app.services.groq_client import GroqLLMClient

    sleep_calls = []

    async def fake_sleep(seconds):
        sleep_calls.append(seconds)

    monkeypatch.setattr("app.services.groq_client.asyncio.sleep", fake_sleep)

    scripted = ScriptedLLM()
    recorded_max_tokens = []
    in_flight = 0
    max_concurrent = 0
    triggered_429 = {"done": False}

    class MockCompletions:
        async def create(self, **kwargs):
            nonlocal in_flight, max_concurrent
            in_flight += 1
            max_concurrent = max(max_concurrent, in_flight)
            try:
                system_prompt = kwargs["messages"][0]["content"]
                user_prompt = kwargs["messages"][1]["content"]
                recorded_max_tokens.append((system_prompt.splitlines()[0], kwargs["max_tokens"]))

                if "Literature Research Agent" in system_prompt and not triggered_429["done"]:
                    triggered_429["done"] = True
                    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                    resp = httpx.Response(status_code=429, headers={"retry-after": "9"}, request=req)
                    raise RateLimitError(
                        "Rate limit reached on output tokens per minute.",
                        response=resp,
                        body={"error": {"message": "Rate limit reached on output tokens per minute."}},
                    )

                payload = await scripted.complete_json(system_prompt=system_prompt, user_prompt=user_prompt)
                msg = type("Msg", (), {"content": json.dumps(payload)})()
                choice = type("Choice", (), {"message": msg, "finish_reason": "stop"})()
                return type("Resp", (), {"choices": [choice]})()
            finally:
                in_flight -= 1

    cfg = Settings(
        groq_api_key="gsk_test_valid_key",
        llm_max_output_tokens=350,
        llm_max_concurrency=1,
        llm_min_request_interval_seconds=0.0,
        llm_retry_base_delay_seconds=4.0,
    )
    groq_client = GroqLLMClient(cfg)
    groq_client._client = type("FakeAsyncGroq", (), {"chat": type("Chat", (), {"completions": MockCompletions()})()})()

    workflow = build_research_workflow(
        llm_client=groq_client,
        searxng_client=ScriptedSearXNG(),
    )

    final_state = await workflow.ainvoke(
        {
            "run_id": "e2e_groq_429",
            "query": "Autonomous multi-agent research systems",
            "iteration": 0,
            "max_iterations": 2,
            "author_details": {"name": "Rate Limit Verifier"},
            "agent_outputs": {},
            "raw_sources": [],
            "search_logs": [],
            "progress_events": [],
            "errors": [],
        }
    )

    # Specialized agents use conservative per-agent budgets (350 for background/technical, 450 for literature/analysis)
    agent_token_pairs = [
        (label, tok)
        for label, tok in recorded_max_tokens
        if "Research Agent" in label or "Analysis Agent" in label
    ]
    assert len(agent_token_pairs) == 6
    for label, tok in agent_token_pairs:
        if "Literature Research Agent" in label or "Analysis Agent" in label:
            assert tok == 450
        else:
            assert tok == 350
    # Concurrent Groq calls serialized to 1
    assert max_concurrent == 1
    # 429 retry respected retry-after (9s + 0.5s buffer)
    assert triggered_429["done"] is True
    assert any(s >= 9.5 for s in sleep_calls)
    # Full pipeline finished cleanly
    assert final_state["reflection"]["completeness_score"] == 88
    assert final_state["synthesized_report"]["title"] == "Autonomous Multi-Agent Research Synthesis"
    assert len(final_state["ieee_paper"]["sections"]) == 8
