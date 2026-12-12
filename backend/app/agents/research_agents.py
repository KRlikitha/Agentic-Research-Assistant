"""Module 4 & Module 5: Four Specialized Research Agents + SearXNG Retrieval."""

import asyncio
import logging
from typing import Any, Dict, List, Tuple

from app.agents.planner import AGENT_ROLES
from app.errors import MissingAPIKeyError
from app.services.groq_client import GroqLLMClient, resolve_stage_max_tokens
from app.services.searxng_client import SearXNGClient


logger = logging.getLogger(__name__)


AGENT_INSTRUCTIONS: Dict[str, str] = {
    "background": (
        "You are the Background Research Agent. Focus on foundational concepts, "
        "definitions, taxonomy, and historical evolution."
    ),
    "literature": (
        "You are the Literature Research Agent. Focus on prior academic work, "
        "related studies, benchmarks, and recent developments."
    ),
    "technical": (
        "You are the Technical Research Agent. Focus on technical architectures, "
        "algorithms, workflows, methods, and practical applications."
    ),
    "analysis": (
        "You are the Analysis Agent. Focus on comparative evaluations, trade-offs, "
        "challenges, limitations, and future opportunities."
    ),
}


def _select_sources_for_prompt(sources: List[Dict[str, Any]], max_sources: int) -> List[Dict[str, Any]]:
    """Prioritize extracted sources over snippet-only sources within the prompt budget."""
    if len(sources) <= max_sources:
        return sources
    prioritized = sorted(
        sources,
        key=lambda s: (0 if s.get("access_status") == "extracted" else 1),
    )
    return prioritized[:max_sources]


def _format_sources_for_agent(
    sources: List[Dict[str, Any]],
    max_excerpt_chars: int = 800,
    max_sources: int = 6,
) -> str:
    """Format retrieved SearXNG sources into compact, bounded context blocks."""
    if not sources:
        return "NO SOURCES RETRIEVED."

    selected = _select_sources_for_prompt(sources, max_sources=max_sources)
    blocks: List[str] = []
    for idx, src in enumerate(selected, start=1):
        body = src.get("extracted_text") or src.get("snippet") or "No textual content extracted."
        blocks.append(
            f"[S{idx}] {src.get('title', 'Untitled')} ({src.get('published_date', 'n.d.')})\n"
            f"URL: {src.get('url', '')}\n"
            f"Excerpt: {body[:max_excerpt_chars]}"
        )
    return "\n\n".join(blocks)


async def run_specialized_agent(
    agent_key: str,
    main_query: str,
    subtasks: List[str],
    search_queries: List[str],
    existing_findings: str,
    llm: GroqLLMClient,
    searxng: SearXNGClient,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Execute one specialized agent with fault isolation so one failure never aborts peers."""
    role_title = AGENT_ROLES[agent_key]

    if not search_queries:
        return (
            {
                "agent": agent_key,
                "role_title": role_title,
                "status": "completed",
                "assigned_subtasks": subtasks,
                "search_queries_executed": [],
                "summary": "No additional queries assigned in this iteration.",
                "key_findings": [],
                "cited_urls": [],
                "sources_collected_count": 0,
                "error": None,
            },
            [],
            [],
        )

    try:
        retrieved_sources, search_logs = await searxng.search_and_extract(
            queries=search_queries,
            agent_name=agent_key,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        err_msg = f"SearXNG retrieval error for {role_title}: {exc}"
        logger.warning(err_msg)
        return (
            {
                "agent": agent_key,
                "role_title": role_title,
                "status": "failed",
                "assigned_subtasks": subtasks,
                "search_queries_executed": search_queries,
                "summary": (
                    f"{role_title} could not retrieve web sources ({exc}). "
                    "Other agents continue independently."
                ),
                "key_findings": [],
                "cited_urls": [],
                "sources_collected_count": 0,
                "error": err_msg,
            },
            [],
            [
                {
                    "agent": agent_key,
                    "query": q,
                    "result_count": 0,
                    "status": "error",
                    "error": str(exc),
                }
                for q in search_queries
            ],
        )

    if not retrieved_sources:
        return (
            {
                "agent": agent_key,
                "role_title": role_title,
                "status": "completed",
                "assigned_subtasks": subtasks,
                "search_queries_executed": search_queries,
                "summary": (
                    "SearXNG returned no accessible web sources for the executed queries in this pass. "
                    "No findings were fabricated."
                ),
                "key_findings": [],
                "cited_urls": [],
                "sources_collected_count": 0,
                "error": "No search results returned by SearXNG for this agent's queries.",
            },
            [],
            search_logs,
        )

    valid_urls = {src["url"] for src in retrieved_sources}
    settings = getattr(llm, "settings", None)
    excerpt_chars = int(getattr(settings, "agent_source_excerpt_chars", 800) or 800)
    max_prompt_sources = int(getattr(settings, "agent_max_sources_in_prompt", 6) or 6)
    formatted_sources = _format_sources_for_agent(
        retrieved_sources,
        max_excerpt_chars=excerpt_chars,
        max_sources=max_prompt_sources,
    )

    system_prompt = (
        f"{AGENT_INSTRUCTIONS[agent_key]}\n"
        "GROUNDING: Use ONLY the provided sources; never invent URLs, metrics, or facts. "
        "Note gaps honestly.\n"
        "Return compact JSON:\n"
        "{\n"
        '  "summary": "Concise 1-2 paragraph synthesis (<=110 words).",\n'
        '  "key_findings": ["3-4 concise evidence-backed findings (<=18 words each)"],\n'
        '  "cited_urls": ["up to 4 exact URLs from sources"]\n'
        "}"
    )

    prior_note = (
        f"\nPrior findings (expand without repeating): {existing_findings[:500]}\n"
        if existing_findings
        else ""
    )
    user_prompt = (
        f"Topic: {main_query}\n"
        f"Subtasks: {'; '.join(subtasks[:4])}"
        f"{prior_note}\n"
        f"Sources:\n{formatted_sources}"
    )

    max_tokens = resolve_stage_max_tokens(llm, "agent", 350)

    def _validate_agent_output(parsed: Dict[str, Any]) -> Tuple[bool, str]:
        if not str(parsed.get("summary") or "").strip():
            return False, "Missing non-empty 'summary'."
        if not isinstance(parsed.get("key_findings"), list):
            return False, "'key_findings' must be a list."
        return True, ""

    try:
        parsed = await llm.complete_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            required_keys=["summary", "key_findings"],
            schema_validator=_validate_agent_output,
            stage_name=f"agent_{agent_key}",
        )
    except asyncio.CancelledError:
        raise
    except MissingAPIKeyError:
        raise
    except Exception as exc:
        err_msg = f"{role_title} LLM synthesis failed after retrieving {len(retrieved_sources)} source(s): {exc}"
        logger.error(err_msg)
        return (
            {
                "agent": agent_key,
                "role_title": role_title,
                "status": "failed",
                "assigned_subtasks": subtasks,
                "search_queries_executed": search_queries,
                "summary": (
                    f"{role_title} retrieved {len(retrieved_sources)} source(s), but LLM synthesis failed: {exc}"
                ),
                "key_findings": [],
                "cited_urls": [src["url"] for src in retrieved_sources[:3]],
                "sources_collected_count": len(retrieved_sources),
                "error": str(exc),
            },
            retrieved_sources,
            search_logs,
        )

    summary = str(parsed.get("summary") or "").strip()
    key_findings = [str(f).strip() for f in (parsed.get("key_findings") or []) if str(f).strip()]
    raw_cited = [str(u).strip() for u in (parsed.get("cited_urls") or []) if str(u).strip()]
    verified_cited = [u for u in raw_cited if u in valid_urls]
    if not verified_cited and retrieved_sources:
        verified_cited = [src["url"] for src in retrieved_sources[:3]]

    if not summary:
        summary = "Retrieved web sources were analyzed, but the model returned an incomplete summary."

    agent_output = {
        "agent": agent_key,
        "role_title": role_title,
        "status": "completed",
        "assigned_subtasks": subtasks,
        "search_queries_executed": search_queries,
        "summary": summary,
        "key_findings": key_findings,
        "cited_urls": verified_cited,
        "sources_collected_count": len(retrieved_sources),
        "error": None,
    }
    return agent_output, retrieved_sources, search_logs
