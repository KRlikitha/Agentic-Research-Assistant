"""Module 7: Gap Analysis and Iteration Control."""

import asyncio
import logging
from typing import Any, Dict, List, Tuple

from app.errors import MissingAPIKeyError
from app.services.groq_client import GroqLLMClient, resolve_stage_max_tokens


logger = logging.getLogger(__name__)
VALID_AGENT_KEYS = {"background", "literature", "technical", "analysis"}


async def run_gap_analysis(
    query: str,
    research_plan: Dict[str, Any],
    agent_outputs: Dict[str, Dict[str, Any]],
    reflection: Dict[str, Any],
    sources_count: int,
    iteration: int,
    max_iterations: int,
    llm: GroqLLMClient,
) -> Dict[str, Any]:
    """Identify missing research aspects and decide whether another search iteration is warranted."""
    # Enforce strict iteration cap upfront to avoid an unnecessary Groq API call on the final pass
    if iteration >= max_iterations:
        logger.info(
            "Gap analysis reached max_iterations (%d/%d); skipping LLM follow-up query call.",
            iteration,
            max_iterations,
        )
        weak = [str(x).strip() for x in (reflection.get("weak_or_incomplete_findings") or []) if str(x).strip()]
        return {
            "missing_aspects": weak[:4],
            "insufficient_subtasks": [],
            "follow_up_queries": {},
            "should_continue": False,
            "decision_reason": (
                f"Reached maximum configured research iteration limit ({max_iterations}). "
                "Proceeding to report synthesis with all gathered evidence."
            ),
        }

    system_prompt = (
        "You are the Gap Analysis Module in an Agentic Research Assistant.\n"
        "Identify missing aspects and insufficiently covered subtasks from the reflection critique. "
        "Propose targeted follow-up search queries only for agent keys ('background', 'literature', 'technical', 'analysis') that need them.\n\n"
        "Be concise: max 3 missing_aspects, max 2 queries per needed agent, decision_reason <= 30 words.\n"
        "Return JSON:\n"
        "{\n"
        '  "missing_aspects": ["aspect 1"],\n'
        '  "insufficient_subtasks": ["subtask 1"],\n'
        '  "follow_up_queries": {"background": [], "literature": [], "technical": [], "analysis": []},\n'
        '  "should_continue": false,\n'
        '  "decision_reason": "Brief rationale."\n'
        "}"
    )

    agent_stats = {
        k: {
            "status": (agent_outputs.get(k) or {}).get("status", "pending"),
            "sources": (agent_outputs.get(k) or {}).get("sources_collected_count", 0),
        }
        for k in VALID_AGENT_KEYS
    }
    user_prompt = (
        f"Research Query: {query}\n"
        f"Current Iteration: {iteration} of {max_iterations}\n"
        f"Total Sources Collected: {sources_count}\n"
        f"Reflection Score: {reflection.get('completeness_score', 0)}/100\n"
        f"Reflection Assessment: {str(reflection.get('overall_assessment', ''))[:300]}\n"
        f"Weak/Incomplete Findings: {(reflection.get('weak_or_incomplete_findings') or [])[:4]}\n"
        f"Contradictions: {(reflection.get('contradictions') or [])[:3]}\n"
        f"Agent Coverage: {agent_stats}"
    )

    max_tokens = resolve_stage_max_tokens(llm, "gap_analysis", 350)

    def _validate_gap(parsed: Dict[str, Any]) -> Tuple[bool, str]:
        if not str(parsed.get("decision_reason") or "").strip():
            return False, "Missing non-empty 'decision_reason'."
        return True, ""

    try:
        parsed = await llm.complete_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            required_keys=["should_continue", "decision_reason"],
            schema_validator=_validate_gap,
            stage_name="gap_analysis",
        )
    except asyncio.CancelledError:
        raise
    except MissingAPIKeyError:
        raise
    except Exception as exc:
        logger.error("Gap analysis LLM failed after retries; proceeding to synthesis: %s", exc)
        weak = [str(x).strip() for x in (reflection.get("weak_or_incomplete_findings") or []) if str(x).strip()]
        return {
            "missing_aspects": weak[:4],
            "insufficient_subtasks": [],
            "follow_up_queries": {},
            "should_continue": False,
            "decision_reason": (
                f"Gap analysis fallback triggered due to LLM error ({exc}); proceeding to synthesis."
            ),
            "error": str(exc),
        }

    missing_aspects = [str(x).strip() for x in (parsed.get("missing_aspects") or []) if str(x).strip()]
    insufficient_subtasks = [str(x).strip() for x in (parsed.get("insufficient_subtasks") or []) if str(x).strip()]

    raw_follow_ups = parsed.get("follow_up_queries") or {}
    follow_up_queries: Dict[str, List[str]] = {}
    if isinstance(raw_follow_ups, dict):
        for agent_key, queries in raw_follow_ups.items():
            if agent_key in VALID_AGENT_KEYS and isinstance(queries, list):
                cleaned = [str(q).strip() for q in queries if str(q).strip()]
                if cleaned:
                    follow_up_queries[agent_key] = cleaned[:2]

    # Enforce strict iteration cap so the workflow always terminates cleanly
    if iteration >= max_iterations:
        should_continue = False
        decision_reason = (
            f"Reached maximum configured research iteration limit ({max_iterations}). "
            "Proceeding to report synthesis with all gathered evidence."
        )
    else:
        llm_wants_more = bool(parsed.get("should_continue")) or bool(reflection.get("requires_additional_research"))
        has_queries = any(len(v) > 0 for v in follow_up_queries.values())
        if llm_wants_more and not has_queries and (missing_aspects or sources_count < 4):
            # Build targeted fallback queries for whichever agents collected fewest sources
            weakest_agents = sorted(
                VALID_AGENT_KEYS,
                key=lambda k: (agent_outputs.get(k) or {}).get("sources_collected_count", 0),
            )[:2]
            for idx, ag in enumerate(weakest_agents):
                topic_hint = missing_aspects[idx] if idx < len(missing_aspects) else f"{ag} evaluation"
                follow_up_queries[ag] = [f"{query} {topic_hint}"[:120]]
            has_queries = True

        should_continue = bool(llm_wants_more and has_queries)
        decision_reason = str(
            parsed.get("decision_reason")
            or (
                "Important research gaps identified; dispatching targeted follow-up queries."
                if should_continue
                else "Research coverage is sufficient across specialized agents; proceeding to report synthesis."
            )
        ).strip()

    return {
        "missing_aspects": missing_aspects,
        "insufficient_subtasks": insufficient_subtasks,
        "follow_up_queries": follow_up_queries,
        "should_continue": should_continue,
        "decision_reason": decision_reason,
    }
