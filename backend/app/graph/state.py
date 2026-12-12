"""Shared LangGraph state definition and reducers."""

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


def merge_dicts(left: Optional[Dict[str, Any]], right: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge dictionary updates across parallel LangGraph agent nodes."""
    merged = dict(left or {})
    if right:
        merged.update(right)
    return merged


def keep_last(_left: Optional[str], right: Optional[str]) -> str:
    """Keep the most recent scalar string update across parallel nodes."""
    return right if right is not None else (_left or "")


class ResearchState(TypedDict, total=False):
    """Shared state flowing through all LangGraph research workflow nodes."""

    run_id: str
    query: str
    iteration: int
    max_iterations: int
    author_details: Optional[Dict[str, Any]]

    current_stage: Annotated[str, keep_last]
    research_plan: Dict[str, Any]
    agent_tasks: Dict[str, Dict[str, Any]]

    # Parallel fan-out / fan-in fields
    agent_outputs: Annotated[Dict[str, Dict[str, Any]], merge_dicts]
    raw_sources: Annotated[List[Dict[str, Any]], operator.add]
    search_logs: Annotated[List[Dict[str, Any]], operator.add]
    progress_events: Annotated[List[Dict[str, Any]], operator.add]

    # Consolidated & downstream synthesis fields
    sources: List[Dict[str, Any]]
    reflection: Dict[str, Any]
    gap_analysis: Dict[str, Any]
    synthesized_report: Dict[str, Any]
    ieee_paper: Dict[str, Any]
    errors: Annotated[List[str], operator.add]
