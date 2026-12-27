"""Module 4 & Module 5: Four Specialized Research Agents + SearXNG Retrieval."""

import asyncio
import logging
import re
from typing import Any, Dict, List, Tuple

from app.agents.planner import AGENT_ROLES
from app.errors import MissingAPIKeyError
from app.services.groq_client import GroqLLMClient, resolve_stage_max_tokens
from app.services.searxng_client import SearXNGClient


logger = logging.getLogger(__name__)


AGENT_INSTRUCTIONS: Dict[str, str] = {
    "background": (
        "You are the Background Research Agent. Focus on core concepts, "
        "definitions, taxonomy, and historical evolution."
    ),
    "literature": (
        "You are the Literature Research Agent. Focus on key prior studies, "
        "benchmarks, and recent advances without repeating full paper titles unnecessarily."
    ),
    "technical": (
        "You are the Technical Research Agent. Focus on technical architectures, "
        "algorithms, workflows, methods, and practical applications."
    ),
    "analysis": (
        "You are the Analysis Agent. Focus on concise comparative evaluations, "
        "trade-offs, limitations, and future opportunities."
    ),
}

_AGENT_OUTPUT_LIMITS: Dict[str, Dict[str, int]] = {
    "background": {"summary_words": 75, "findings_count": 3, "finding_words": 15},
    "literature": {"summary_words": 70, "findings_count": 3, "finding_words": 14},
    "technical": {"summary_words": 75, "findings_count": 3, "finding_words": 15},
    "analysis": {"summary_words": 70, "findings_count": 3, "finding_words": 14},
}

_DEFAULT_AGENT_MAX_TOKENS: Dict[str, int] = {
    "background": 350,
    "literature": 450,
    "technical": 350,
    "analysis": 450,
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
    """Format retrieved SearXNG sources into compact, bounded context blocks without verbose URL query strings."""
    if not sources:
        return "NO SOURCES RETRIEVED."

    selected = _select_sources_for_prompt(sources, max_sources=max_sources)
    blocks: List[str] = []
    for idx, src in enumerate(selected, start=1):
        body = (src.get("extracted_text") or src.get("snippet") or "No textual content extracted.").strip()
        domain = (src.get("domain") or "").strip()
        meta_suffix = f" | {domain}" if domain else ""
        blocks.append(
            f"[S{idx}] {src.get('title', 'Untitled')} ({src.get('published_date', 'n.d.')}){meta_suffix}\n"
            f"Excerpt: {body[:max_excerpt_chars]}"
        )
    return "\n\n".join(blocks)


def _resolve_cited_urls(
    parsed: Dict[str, Any],
    prompt_sources: List[Dict[str, Any]],
    valid_urls: set[str],
) -> List[str]:
    """Map compact cited_source_ids (and legacy cited_urls) strictly to verified retrieved URLs."""
    resolved: List[str] = []
    raw_ids = parsed.get("cited_source_ids")
    if isinstance(raw_ids, list):
        for item in raw_ids:
            sid = None
            if isinstance(item, int) and not isinstance(item, bool):
                sid = item
            else:
                match = re.fullmatch(r"\s*\[?[Ss]?(\d+)\]?\s*", str(item))
                if match:
                    sid = int(match.group(1))
            if sid is not None and 1 <= sid <= len(prompt_sources):
                url = str(prompt_sources[sid - 1].get("url") or "").strip()
                if url and url in valid_urls:
                    resolved.append(url)

    raw_cited = parsed.get("cited_urls")
    if isinstance(raw_cited, list):
        for item in raw_cited:
            url = str(item).strip()
            if url and url in valid_urls:
                resolved.append(url)

    return list(dict.fromkeys(resolved))[:4]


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
    prompt_sources = _select_sources_for_prompt(retrieved_sources, max_sources=max_prompt_sources)
    formatted_sources = _format_sources_for_agent(
        prompt_sources,
        max_excerpt_chars=excerpt_chars,
        max_sources=max_prompt_sources,
    )
    compact_sources = _format_sources_for_agent(
        prompt_sources[:4],
        max_excerpt_chars=min(excerpt_chars, 260),
        max_sources=4,
    )

    limits = _AGENT_OUTPUT_LIMITS[agent_key]
    system_prompt = (
        f"{AGENT_INSTRUCTIONS[agent_key]}\n"
        "GROUNDING: Use ONLY the provided sources; never invent facts, metrics, or citations. "
        "Note gaps honestly.\n"
        "Output minified single-line JSON (no indentation or extra newlines):\n"
        "{"
        f'"summary":"Concise synthesis (<={limits["summary_words"]} words)",'
        f'"key_findings":["{limits["findings_count"]} evidence-backed bullets (<={limits["finding_words"]} words each)"],'
        '"cited_source_ids":[1,2]'
        "}\n"
        "Use up to 4 integer IDs matching [S1]..[Sn]. Do NOT repeat URLs."
    )

    prior_note = (
        f"\nPrior (do not repeat): {existing_findings[:350]}\n"
        if existing_findings
        else ""
    )
    compact_prior_note = (
        f"\nPrior (do not repeat): {existing_findings[:180]}\n"
        if existing_findings
        else ""
    )
    user_prompt = (
        f"Topic: {main_query}\n"
        f"Subtasks: {'; '.join(subtasks[:3])}"
        f"{prior_note}\n"
        f"Sources:\n{formatted_sources}"
    )
    compact_user_prompt = (
        f"Topic: {main_query}\n"
        f"Subtasks: {'; '.join(subtasks[:2])}"
        f"{compact_prior_note}\n"
        f"Sources:\n{compact_sources}"
    )

    max_tokens = resolve_stage_max_tokens(
        llm,
        f"agent_{agent_key}",
        _DEFAULT_AGENT_MAX_TOKENS[agent_key],
    )

    def _validate_agent_output(parsed: Dict[str, Any]) -> Tuple[bool, str]:
        if not str(parsed.get("summary") or "").strip():
            return False, "Missing non-empty 'summary'."
        if not isinstance(parsed.get("key_findings"), list):
            return False, "'key_findings' must be a list."
        return True, ""

    try:
        try:
            parsed = await llm.complete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                required_keys=["summary", "key_findings"],
                schema_validator=_validate_agent_output,
                stage_name=f"agent_{agent_key}",
                compact_user_prompt=compact_user_prompt,
            )
        except TypeError as exc:
            # Support minimal test stubs whose complete_json signature predates compact_user_prompt
            if "compact_user_prompt" not in str(exc):
                raise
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
    verified_cited = _resolve_cited_urls(parsed, prompt_sources, valid_urls)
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
