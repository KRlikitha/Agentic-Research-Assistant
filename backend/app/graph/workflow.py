"""LangGraph StateGraph implementing the multi-agent research workflow."""

import asyncio
from datetime import datetime, timezone
import logging
from typing import Any, Callable, Dict, List, Optional

from langgraph.graph import END, START, StateGraph

from app.agents.gap_analysis import run_gap_analysis
from app.agents.ieee_formatter import generate_ieee_paper
from app.agents.planner import AGENT_ROLES, generate_research_plan
from app.agents.reflection import consolidate_sources, run_reflection
from app.agents.research_agents import run_specialized_agent
from app.agents.synthesizer import synthesize_report
from app.errors import MissingAPIKeyError
from app.graph.state import ResearchState
from app.services.groq_client import GroqLLMClient
from app.services.searxng_client import SearXNGClient


logger = logging.getLogger(__name__)


def _event(stage: str, message: str) -> Dict[str, str]:
    return {
        "stage": stage,
        "message": message,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def build_research_workflow(
    llm_client: GroqLLMClient,
    searxng_client: SearXNGClient,
    on_state_update: Optional[Callable[[Dict[str, Any]], None]] = None,
):
    """Construct and compile the LangGraph StateGraph for end-to-end research."""

    async def research_planning_node(state: ResearchState) -> Dict[str, Any]:
        plan = await generate_research_plan(state["query"], llm_client)
        update = {
            "current_stage": "research_planning",
            "research_plan": plan,
            "iteration": 0,
            "progress_events": [
                _event(
                    "research_planning",
                    f"Generated research plan with {len(plan.get('key_themes', []))} key themes across 4 specialized agents.",
                )
            ],
        }
        if on_state_update:
            on_state_update(update)
        return update

    async def task_assignment_node(state: ResearchState) -> Dict[str, Any]:
        next_iteration = int(state.get("iteration", 0)) + 1
        plan = state.get("research_plan") or {}
        gap_analysis = state.get("gap_analysis") or {}
        follow_ups = gap_analysis.get("follow_up_queries") or {}

        tasks: Dict[str, Dict[str, Any]] = {}
        if next_iteration == 1:
            for item in plan.get("assignments", []):
                agent_key = item["agent"]
                tasks[agent_key] = {
                    "subtasks": item.get("subtasks", []),
                    "search_queries": item.get("search_queries", []),
                }
            msg = "Assigned initial research subtasks and search queries to Background, Literature, Technical, and Analysis agents."
        else:
            missing = gap_analysis.get("missing_aspects") or []
            for agent_key in AGENT_ROLES:
                queries = follow_ups.get(agent_key, [])
                subtasks = missing if queries else []
                tasks[agent_key] = {
                    "subtasks": subtasks,
                    "search_queries": queries,
                }
            active_agents = [k for k, v in tasks.items() if v["search_queries"]]
            msg = f"Iteration {next_iteration}: Dispatched targeted follow-up queries to {', '.join(active_agents) or 'agents'}."

        update = {
            "current_stage": "task_assignment",
            "iteration": next_iteration,
            "agent_tasks": tasks,
            "progress_events": [_event("task_assignment", msg)],
        }
        if on_state_update:
            on_state_update(update)
        return update

    def _make_agent_node(agent_key: str):
        async def _agent_node(state: ResearchState) -> Dict[str, Any]:
            task = (state.get("agent_tasks") or {}).get(agent_key) or {}
            subtasks = task.get("subtasks") or []
            queries = task.get("search_queries") or []
            prev_obj = (state.get("agent_outputs") or {}).get(agent_key) or {}
            prior = prev_obj.get("summary", "")

            try:
                output, sources, logs = await run_specialized_agent(
                    agent_key=agent_key,
                    main_query=state["query"],
                    subtasks=subtasks,
                    search_queries=queries,
                    existing_findings=prior,
                    llm=llm_client,
                    searxng=searxng_client,
                )
            except asyncio.CancelledError:
                raise
            except MissingAPIKeyError:
                raise
            except Exception as exc:
                logger.exception("Unhandled error in %s agent node", agent_key)
                output = {
                    "agent": agent_key,
                    "role_title": AGENT_ROLES[agent_key],
                    "status": "failed",
                    "assigned_subtasks": subtasks,
                    "search_queries_executed": queries,
                    "summary": f"{AGENT_ROLES[agent_key]} failed unexpectedly: {exc}",
                    "key_findings": [],
                    "cited_urls": [],
                    "sources_collected_count": 0,
                    "error": str(exc),
                }
                sources, logs = [], []

            node_errors: List[str] = []
            if output.get("status") == "failed" and output.get("error"):
                node_errors.append(f"{AGENT_ROLES[agent_key]}: {output['error']}")

            # Merge with prior agent findings on iteration > 1
            if prior and output.get("status") == "failed":
                # Keep prior successful findings intact while surfacing iteration-2 error
                merged_output = dict(prev_obj)
                merged_output["error"] = output.get("error")
                merged_output["sources_collected_count"] = (
                    prev_obj.get("sources_collected_count", 0) + output.get("sources_collected_count", 0)
                )
                merged_output["search_queries_executed"] = list(
                    dict.fromkeys((prev_obj.get("search_queries_executed") or []) + output.get("search_queries_executed", []))
                )
                output = merged_output
            elif prior and output.get("sources_collected_count", 0) > 0:
                output["summary"] = f"{prior}\n\n[Additional Iteration Findings]\n{output['summary']}"
                output["key_findings"] = list(dict.fromkeys((prev_obj.get("key_findings") or []) + output["key_findings"]))
                output["cited_urls"] = list(dict.fromkeys((prev_obj.get("cited_urls") or []) + output["cited_urls"]))
                output["search_queries_executed"] = list(
                    dict.fromkeys((prev_obj.get("search_queries_executed") or []) + output["search_queries_executed"])
                )
                output["sources_collected_count"] = prev_obj.get("sources_collected_count", 0) + output["sources_collected_count"]
            elif prior and not queries:
                output = dict(prev_obj)

            iteration_num = state.get("iteration", 1)
            if output.get("status") == "failed":
                event_msg = (
                    f"{AGENT_ROLES[agent_key]} encountered an error in iteration {iteration_num} "
                    f"({output.get('error')}); remaining agents continue."
                )
            else:
                event_msg = (
                    f"{AGENT_ROLES[agent_key]} finished iteration {iteration_num} "
                    f"({len(sources)} sources retrieved)."
                )

            update: Dict[str, Any] = {
                "current_stage": "agent_execution",
                "agent_outputs": {agent_key: output},
                "raw_sources": sources,
                "search_logs": logs,
                "progress_events": [_event(f"agent_{agent_key}", event_msg)],
            }
            if node_errors:
                update["errors"] = node_errors
            if on_state_update:
                on_state_update(update)
            return update

        return _agent_node

    async def reflection_node(state: ResearchState) -> Dict[str, Any]:
        consolidated = consolidate_sources(state.get("raw_sources") or [])
        reflection = await run_reflection(
            query=state["query"],
            research_plan=state.get("research_plan") or {},
            agent_outputs=state.get("agent_outputs") or {},
            sources=consolidated,
            llm=llm_client,
        )
        update: Dict[str, Any] = {
            "current_stage": "reflection",
            "sources": consolidated,
            "reflection": reflection,
            "progress_events": [
                _event(
                    "reflection",
                    f"Reflection complete (completeness score: {reflection['completeness_score']}/100, "
                    f"{len(consolidated)} unique sources).",
                )
            ],
        }
        if reflection.get("error"):
            update["errors"] = [f"Reflection fallback: {reflection['error']}"]
        if on_state_update:
            on_state_update(update)
        return update

    async def gap_analysis_node(state: ResearchState) -> Dict[str, Any]:
        gap = await run_gap_analysis(
            query=state["query"],
            research_plan=state.get("research_plan") or {},
            agent_outputs=state.get("agent_outputs") or {},
            reflection=state.get("reflection") or {},
            sources_count=len(state.get("sources") or []),
            iteration=int(state.get("iteration", 1)),
            max_iterations=int(state.get("max_iterations", 2)),
            llm=llm_client,
        )
        update: Dict[str, Any] = {
            "current_stage": "gap_analysis",
            "gap_analysis": gap,
            "progress_events": [
                _event(
                    "gap_analysis",
                    gap["decision_reason"],
                )
            ],
        }
        if gap.get("error"):
            update["errors"] = [f"Gap analysis fallback: {gap['error']}"]
        if on_state_update:
            on_state_update(update)
        return update

    def route_after_gap_analysis(state: ResearchState) -> str:
        gap = state.get("gap_analysis") or {}
        iteration = int(state.get("iteration", 1))
        max_iterations = int(state.get("max_iterations", 2))
        if gap.get("should_continue") and iteration < max_iterations:
            return "task_assignment"
        return "report_synthesis"

    async def report_synthesis_node(state: ResearchState) -> Dict[str, Any]:
        report = await synthesize_report(
            query=state["query"],
            research_plan=state.get("research_plan") or {},
            agent_outputs=state.get("agent_outputs") or {},
            reflection=state.get("reflection") or {},
            gap_analysis=state.get("gap_analysis") or {},
            sources=state.get("sources") or [],
            llm=llm_client,
        )
        update = {
            "current_stage": "report_synthesis",
            "synthesized_report": report,
            "progress_events": [
                _event(
                    "report_synthesis",
                    "Synthesized multi-agent findings into a unified academic research report.",
                )
            ],
        }
        if on_state_update:
            on_state_update(update)
        return update

    async def ieee_formatting_node(state: ResearchState) -> Dict[str, Any]:
        ieee_paper = await generate_ieee_paper(
            query=state["query"],
            synthesized_report=state.get("synthesized_report") or {},
            agent_outputs=state.get("agent_outputs") or {},
            reflection=state.get("reflection") or {},
            gap_analysis=state.get("gap_analysis") or {},
            sources=state.get("sources") or [],
            author_details=state.get("author_details"),
            llm=llm_client,
        )
        update = {
            "current_stage": "ieee_formatting",
            "ieee_paper": ieee_paper,
            "progress_events": [
                _event(
                    "ieee_formatting",
                    f"Formatted IEEE paper with {len(ieee_paper.get('references', []))} verified references.",
                )
            ],
        }
        if on_state_update:
            on_state_update(update)
        return update

    graph = StateGraph(ResearchState)
    graph.add_node("research_planning_node", research_planning_node)
    graph.add_node("task_assignment_node", task_assignment_node)
    graph.add_node("background_agent", _make_agent_node("background"))
    graph.add_node("literature_agent", _make_agent_node("literature"))
    graph.add_node("technical_agent", _make_agent_node("technical"))
    graph.add_node("analysis_agent", _make_agent_node("analysis"))
    graph.add_node("reflection_node", reflection_node)
    graph.add_node("gap_analysis_node", gap_analysis_node)
    graph.add_node("report_synthesis_node", report_synthesis_node)
    graph.add_node("ieee_formatting_node", ieee_formatting_node)

    graph.add_edge(START, "research_planning_node")
    graph.add_edge("research_planning_node", "task_assignment_node")

    for agent_node_name in ["background_agent", "literature_agent", "technical_agent", "analysis_agent"]:
        graph.add_edge("task_assignment_node", agent_node_name)
        graph.add_edge(agent_node_name, "reflection_node")

    graph.add_edge("reflection_node", "gap_analysis_node")
    graph.add_conditional_edges(
        "gap_analysis_node",
        route_after_gap_analysis,
        {
            "task_assignment": "task_assignment_node",
            "report_synthesis": "report_synthesis_node",
        },
    )
    graph.add_edge("report_synthesis_node", "ieee_formatting_node")
    graph.add_edge("ieee_formatting_node", END)

    return graph.compile()
