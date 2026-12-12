"""Tests for Reflection, Source Consolidation, and Gap Analysis modules."""

import pytest

from app.agents.gap_analysis import run_gap_analysis
from app.agents.reflection import consolidate_sources, run_reflection


class FakeLLM:
    def __init__(self, payload):
        self.payload = payload

    async def complete_json(self, **_kwargs):
        return self.payload


def test_consolidate_sources_deduplicates_and_merges_owners():
    raw = [
        {
            "title": "Source A",
            "url": "https://example.com/a",
            "domain": "example.com",
            "snippet": "short",
            "extracted_text": "",
            "author": "Unavailable",
            "published_date": "n.d.",
            "engines": ["google"],
            "agent_owners": ["background"],
            "access_status": "snippet_only",
        },
        {
            "title": "Source A",
            "url": "https://www.example.com/a/",
            "domain": "example.com",
            "snippet": "short",
            "extracted_text": "Long extracted body text from the same article.",
            "author": "Dr. Rao",
            "published_date": "2025-02-01",
            "engines": ["duckduckgo"],
            "agent_owners": ["technical"],
            "access_status": "extracted",
        },
        {
            "title": "Source B",
            "url": "https://example.org/b",
            "domain": "example.org",
            "snippet": "b snippet",
            "extracted_text": "b text",
            "author": "Unavailable",
            "published_date": "n.d.",
            "engines": ["arxiv"],
            "agent_owners": ["literature"],
            "access_status": "extracted",
        },
    ]

    consolidated = consolidate_sources(raw)
    assert len(consolidated) == 2
    assert consolidated[0]["id"] == 1
    assert consolidated[0]["agent_owners"] == ["background", "technical"]
    assert consolidated[0]["author"] == "Dr. Rao"
    assert consolidated[0]["access_status"] == "extracted"
    assert consolidated[1]["id"] == 2


@pytest.mark.asyncio
async def test_reflection_and_gap_analysis_enforce_iteration_limit():
    reflection = await run_reflection(
        query="Edge AI security",
        research_plan={"objective": "Analyze Edge AI security"},
        agent_outputs={
            "background": {"role_title": "Background", "sources_collected_count": 2, "summary": "ok", "key_findings": []},
            "literature": {"role_title": "Literature", "sources_collected_count": 2, "summary": "ok", "key_findings": []},
            "technical": {"role_title": "Technical", "sources_collected_count": 2, "summary": "ok", "key_findings": []},
            "analysis": {"role_title": "Analysis", "sources_collected_count": 1, "summary": "weak", "key_findings": []},
        },
        sources=[{"id": 1, "url": "https://example.com"}],
        llm=FakeLLM(
            {
                "completeness_score": 55,
                "overall_assessment": "Needs deeper benchmark coverage.",
                "weak_or_incomplete_findings": ["Missing benchmark metrics"],
                "repetitive_information": [],
                "contradictions": [],
                "requires_additional_research": True,
            }
        ),
    )
    assert reflection["completeness_score"] == 55
    assert reflection["requires_additional_research"] is True

    # Iteration 1 < max_iterations 2 -> should continue
    gap_iter1 = await run_gap_analysis(
        query="Edge AI security",
        research_plan={"assignments": []},
        agent_outputs={"analysis": {"sources_collected_count": 1}},
        reflection=reflection,
        sources_count=3,
        iteration=1,
        max_iterations=2,
        llm=FakeLLM(
            {
                "missing_aspects": ["Latency vs security benchmarks"],
                "insufficient_subtasks": ["Evaluate trade-offs"],
                "follow_up_queries": {"analysis": ["edge AI security latency benchmarks"]},
                "should_continue": True,
                "decision_reason": "Need quantitative trade-off evidence.",
            }
        ),
    )
    assert gap_iter1["should_continue"] is True
    assert gap_iter1["follow_up_queries"]["analysis"] == ["edge AI security latency benchmarks"]

    # Iteration 2 >= max_iterations 2 -> must stop
    gap_iter2 = await run_gap_analysis(
        query="Edge AI security",
        research_plan={"assignments": []},
        agent_outputs={"analysis": {"sources_collected_count": 1}},
        reflection=reflection,
        sources_count=3,
        iteration=2,
        max_iterations=2,
        llm=FakeLLM(
            {
                "missing_aspects": ["Minor details"],
                "insufficient_subtasks": [],
                "follow_up_queries": {"analysis": ["more queries"]},
                "should_continue": True,
                "decision_reason": "Want more",
            }
        ),
    )
    assert gap_iter2["should_continue"] is False
