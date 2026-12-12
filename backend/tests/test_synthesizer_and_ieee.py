"""Tests for Report Synthesis, Citation Verification, and IEEE Formatting."""

import pytest

from app.agents.ieee_formatter import REQUIRED_IEEE_HEADINGS, generate_ieee_paper
from app.agents.synthesizer import sanitize_citations, synthesize_report
from app.errors import IEEEFormattingError


class FakeLLM:
    def __init__(self, payload):
        self.payload = payload

    async def complete_json(self, **_kwargs):
        return self.payload


def test_sanitize_citations_removes_only_invalid_indices():
    text = "Prior work [1] and [2, 99] showed improvements [45]. Valid multi-cite [1, 2]."
    cleaned = sanitize_citations(text, max_source_id=2)
    assert cleaned == "Prior work [1] and [2] showed improvements. Valid multi-cite [1, 2]."


@pytest.mark.asyncio
async def test_synthesizer_and_ieee_formatter_produce_all_13_parts_and_valid_refs():
    sources = [
        {
            "id": 1,
            "title": "LangGraph Orchestration Patterns",
            "url": "https://example.org/langgraph",
            "domain": "example.org",
            "snippet": "Cyclic graph workflows for agentic systems.",
            "extracted_text": "LangGraph supports cyclic reflection loops and shared state.",
            "published_date": "2025-04-10",
            "author": "A. Researcher",
            "access_status": "extracted",
            "agent_owners": ["technical"],
        },
        {
            "id": 2,
            "title": "SearXNG Metasearch Documentation",
            "url": "https://docs.searxng.org/",
            "domain": "docs.searxng.org",
            "snippet": "Privacy-respecting metasearch engine.",
            "extracted_text": "",
            "published_date": "n.d.",
            "author": "Unavailable",
            "access_status": "snippet_only",
            "agent_owners": ["background", "literature"],
        },
    ]

    agent_outputs = {
        "background": {"role_title": "Background Research Agent", "search_queries_executed": ["q1"], "sources_collected_count": 1, "key_findings": ["k1"], "status": "completed", "summary": "Bg summary"},
        "literature": {"role_title": "Literature Research Agent", "search_queries_executed": ["q2"], "sources_collected_count": 1, "key_findings": ["k2"], "status": "completed", "summary": "Lit summary"},
        "technical": {"role_title": "Technical Research Agent", "search_queries_executed": ["q3"], "sources_collected_count": 1, "key_findings": ["k3"], "status": "completed", "summary": "Tech summary"},
        "analysis": {"role_title": "Analysis Agent", "search_queries_executed": ["q4"], "sources_collected_count": 0, "key_findings": [], "status": "completed", "summary": "Analysis summary"},
    }

    synth_llm = FakeLLM(
        {
            "title": "Multi-Agent Knowledge Synthesis Study",
            "executive_summary": "Overview grounded in [1] and [2].",
            "introduction": "Introduction citing [1] and [99].",
            "literature_overview": "Literature citing [2].",
            "technical_findings": "Technical details from [1].",
            "comparative_analysis": "Comparison [1, 2].",
            "challenges_and_limitations": "Metadata gaps exist [2].",
            "future_directions": "Expand evaluation [1].",
            "conclusion": "Concluding remarks [1].",
            "key_takeaways": ["Cyclic reflection improves completeness [1]."],
        }
    )

    report = await synthesize_report(
        query="Multi-agent research synthesis",
        research_plan={"objective": "Synthesize multi-agent systems"},
        agent_outputs=agent_outputs,
        reflection={"overall_assessment": "Good"},
        gap_analysis={"missing_aspects": []},
        sources=sources,
        llm=synth_llm,
    )
    assert "[99]" not in report["introduction"]
    assert "[1]" in report["introduction"]

    ieee_llm = FakeLLM(
        {
            "paper_title": "Automated Multi-Agent Research Synthesis via LangGraph",
            "abstract": "This paper presents a multi-agent research system [1].",
            "keywords": ["LangGraph", "Qwen3.8-27B", "SearXNG", "IEEE"],
            "sections": [
                {"heading": h, "content": f"Formal IEEE content for {h} citing [1] and [2], never [77]."}
                for h in REQUIRED_IEEE_HEADINGS
            ],
        }
    )

    ieee_paper = await generate_ieee_paper(
        query="Multi-agent research synthesis",
        synthesized_report=report,
        agent_outputs=agent_outputs,
        reflection={"completeness_score": 82},
        gap_analysis={"should_continue": False},
        sources=sources,
        author_details={"name": "Student Researcher", "email": "student@univ.edu"},
        llm=ieee_llm,
    )

    assert ieee_paper["paper_title"] == "Automated Multi-Agent Research Synthesis via LangGraph"
    assert ieee_paper["author_details"]["name"] == "Student Researcher"
    assert len(ieee_paper["sections"]) == 8
    assert [s["heading"] for s in ieee_paper["sections"]] == REQUIRED_IEEE_HEADINGS
    assert all("[77]" not in s["content"] for s in ieee_paper["sections"])
    assert len(ieee_paper["references"]) == 2
    assert "Author(s) unavailable" in ieee_paper["references"][1]
    assert "https://docs.searxng.org/" in ieee_paper["references"][1]
    assert ieee_paper["summary_table"] is not None
    assert len(ieee_paper["citation_warnings"]) >= 1


@pytest.mark.asyncio
async def test_ieee_formatter_rejects_incomplete_paper_instead_of_hiding_missing_sections():
    incomplete_llm = FakeLLM(
        {
            "paper_title": "Incomplete Paper",
            "abstract": "Short abstract.",
            "keywords": ["AI"],
            "sections": [
                {"heading": "I. Introduction", "content": "Only one section returned."},
            ],
        }
    )

    with pytest.raises(IEEEFormattingError, match="incomplete manuscript"):
        await generate_ieee_paper(
            query="Test query",
            synthesized_report={"title": "Report", "executive_summary": "Summary"},
            agent_outputs={},
            reflection={"completeness_score": 50},
            gap_analysis={"missing_aspects": []},
            sources=[],
            author_details=None,
            llm=incomplete_llm,
        )
