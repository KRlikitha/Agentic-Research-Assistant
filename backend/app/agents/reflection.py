"""Module 6: Reflection and Global Source Consolidation."""

import asyncio
import logging
from typing import Any, Dict, List, Tuple

from app.errors import MissingAPIKeyError
from app.services.groq_client import GroqLLMClient, resolve_stage_max_tokens
from app.services.searxng_client import normalize_url


logger = logging.getLogger(__name__)


def consolidate_sources(raw_sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate sources across agents and assign canonical 1-based citation IDs."""
    merged_by_norm: Dict[str, Dict[str, Any]] = {}

    for src in raw_sources:
        url = (src.get("url") or "").strip()
        if not url:
            continue
        norm = src.get("normalized_url") or normalize_url(url)
        owners = list(src.get("agent_owners") or [])
        if norm not in merged_by_norm:
            entry = dict(src)
            entry["normalized_url"] = norm
            entry["agent_owners"] = sorted(set(owners))
            merged_by_norm[norm] = entry
        else:
            existing = merged_by_norm[norm]
            existing["agent_owners"] = sorted(set(existing.get("agent_owners", []) + owners))
            existing["engines"] = sorted(set(existing.get("engines", []) + list(src.get("engines") or [])))
            # Prefer extracted content over snippet-only if a later fetch succeeded
            if len(src.get("extracted_text", "")) > len(existing.get("extracted_text", "")):
                existing["extracted_text"] = src["extracted_text"]
                existing["access_status"] = src.get("access_status", existing["access_status"])
                existing["fetch_error"] = src.get("fetch_error")
            if existing.get("author") == "Unavailable" and src.get("author", "Unavailable") != "Unavailable":
                existing["author"] = src["author"]
            if existing.get("published_date") == "n.d." and src.get("published_date", "n.d.") != "n.d.":
                existing["published_date"] = src["published_date"]

    consolidated: List[Dict[str, Any]] = []
    for idx, entry in enumerate(merged_by_norm.values(), start=1):
        entry["id"] = idx
        consolidated.append(entry)

    return consolidated


async def run_reflection(
    query: str,
    research_plan: Dict[str, Any],
    agent_outputs: Dict[str, Dict[str, Any]],
    sources: List[Dict[str, Any]],
    llm: GroqLLMClient,
) -> Dict[str, Any]:
    """Review all agent outputs for completeness, repetition, weak claims, and contradictions."""
    agent_summaries = []
    for key in ["background", "literature", "technical", "analysis"]:
        out = agent_outputs.get(key) or {}
        findings = [str(f)[:140] for f in (out.get("key_findings") or [])[:4]]
        status = out.get("status", "completed")
        err_note = f"\nError: {out['error']}" if out.get("error") else ""
        agent_summaries.append(
            f"### {out.get('role_title', key)} [{status}]\n"
            f"Sources: {out.get('sources_collected_count', 0)}{err_note}\n"
            f"Summary: {str(out.get('summary', 'No output'))[:500]}\n"
            f"Key Findings: {findings}"
        )

    system_prompt = (
        "You are the Reflection Module in an Agentic Research Assistant.\n"
        "Review all four specialized agent outputs against the research plan. "
        "Identify weak/incomplete findings, repetition, contradictions, and whether more search is needed.\n\n"
        "Be concise: overall_assessment <= 45 words, max 3 short items per list.\n"
        "Return JSON:\n"
        "{\n"
        '  "completeness_score": 0,\n'
        '  "overall_assessment": "Concise quality evaluation",\n'
        '  "weak_or_incomplete_findings": ["item 1"],\n'
        '  "repetitive_information": ["item 1"],\n'
        '  "contradictions": ["item 1"],\n'
        '  "requires_additional_research": true\n'
        "}\n"
        "completeness_score must be an integer 0-100."
    )

    user_prompt = (
        f"Research Query: {query}\n"
        f"Plan Objective: {str(research_plan.get('objective', ''))[:250]}\n"
        f"Total Deduplicated Sources Retrieved: {len(sources)}\n\n"
        + "\n\n".join(agent_summaries)
    )

    max_tokens = resolve_stage_max_tokens(llm, "reflection", 350)

    def _validate_reflection(parsed: Dict[str, Any]) -> Tuple[bool, str]:
        try:
            int(parsed.get("completeness_score"))
        except (TypeError, ValueError):
            return False, "'completeness_score' must be an integer 0-100."
        if not str(parsed.get("overall_assessment") or "").strip():
            return False, "Missing non-empty 'overall_assessment'."
        return True, ""

    try:
        parsed = await llm.complete_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            required_keys=["completeness_score", "overall_assessment"],
            schema_validator=_validate_reflection,
            stage_name="reflection",
        )
    except asyncio.CancelledError:
        raise
    except MissingAPIKeyError:
        raise
    except Exception as exc:
        logger.error("Reflection LLM failed after retries; using conservative fallback: %s", exc)
        fallback_score = min(75, max(15, len(sources) * 10)) if sources else 15
        failed_agents = [
            out.get("role_title", k)
            for k, out in agent_outputs.items()
            if (out or {}).get("status") == "failed"
        ]
        weak_notes = [f"Reflection fallback triggered due to LLM error: {exc}"]
        if failed_agents:
            weak_notes.append(f"Agents with errors: {', '.join(failed_agents)}")
        return {
            "completeness_score": fallback_score,
            "overall_assessment": (
                f"Automated reflection encountered an LLM error ({exc}); "
                f"proceeding with {len(sources)} consolidated source(s)."
            ),
            "weak_or_incomplete_findings": weak_notes,
            "repetitive_information": [],
            "contradictions": [],
            "requires_additional_research": False,
            "error": str(exc),
        }

    try:
        score = int(parsed.get("completeness_score", 65))
    except (TypeError, ValueError):
        score = 65
    score = max(0, min(100, score))

    requires_more = bool(parsed.get("requires_additional_research", score < 75))
    if len(sources) == 0:
        requires_more = True
        score = min(score, 25)

    return {
        "completeness_score": score,
        "overall_assessment": str(parsed.get("overall_assessment") or "Reflection completed.").strip(),
        "weak_or_incomplete_findings": [
            str(x).strip() for x in (parsed.get("weak_or_incomplete_findings") or []) if str(x).strip()
        ],
        "repetitive_information": [
            str(x).strip() for x in (parsed.get("repetitive_information") or []) if str(x).strip()
        ],
        "contradictions": [str(x).strip() for x in (parsed.get("contradictions") or []) if str(x).strip()],
        "requires_additional_research": requires_more,
    }
