"""In-memory research run manager orchestrating background LangGraph execution."""

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.agents.ieee_formatter import apply_ieee_edits, generate_ieee_paper
from app.agents.planner import AGENT_ROLES
from app.config import Settings, get_settings
from app.errors import MissingAPIKeyError, ResearchAssistantError, RunNotFoundError
from app.graph.workflow import build_research_workflow
from app.models.schemas import (
    AuthorDetails,
    IEEEPaper,
    IEEEUpdateRequest,
    ResearchQueryRequest,
    ResearchRunResponse,
    ResearchRunSummary,
)
from app.services.groq_client import GroqLLMClient
from app.services.searxng_client import SearXNGClient


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunManager:
    """Manages active and completed research runs in memory."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.runs: Dict[str, Dict[str, Any]] = {}
        self.tasks: Dict[str, asyncio.Task] = {}

    def _create_initial_record(self, run_id: str, request: ResearchQueryRequest) -> Dict[str, Any]:
        now = _now_iso()
        max_iter = request.max_iterations or self.settings.max_research_iterations
        author = (request.author_details or AuthorDetails()).model_dump()
        initial_agents = {
            key: {
                "agent": key,
                "role_title": role,
                "status": "pending",
                "assigned_subtasks": [],
                "search_queries_executed": [],
                "summary": "",
                "key_findings": [],
                "cited_urls": [],
                "sources_collected_count": 0,
                "error": None,
            }
            for key, role in AGENT_ROLES.items()
        }
        return {
            "run_id": run_id,
            "query": request.query,
            "status": "queued",
            "current_stage": "queued",
            "iteration": 0,
            "max_iterations": max_iter,
            "author_details": author,
            "created_at": now,
            "updated_at": now,
            "research_plan": None,
            "agent_outputs": initial_agents,
            "search_logs": [],
            "sources": [],
            "reflection": None,
            "gap_analysis": None,
            "synthesized_report": None,
            "ieee_paper": None,
            "progress_events": [
                {
                    "stage": "queued",
                    "message": "Research run created and queued for LangGraph execution.",
                    "timestamp": now,
                }
            ],
            "errors": [],
        }

    def _apply_live_update(self, run_id: str, update: Dict[str, Any]) -> None:
        record = self.runs.get(run_id)
        if not record:
            return
        record["updated_at"] = _now_iso()

        for scalar_key in [
            "current_stage",
            "iteration",
            "research_plan",
            "sources",
            "reflection",
            "gap_analysis",
            "synthesized_report",
            "ieee_paper",
        ]:
            if scalar_key in update:
                record[scalar_key] = update[scalar_key]

        if "agent_tasks" in update and update["current_stage"] == "task_assignment":
            for agent_key, task_info in update["agent_tasks"].items():
                if agent_key in record["agent_outputs"]:
                    if task_info.get("search_queries"):
                        record["agent_outputs"][agent_key]["status"] = "running"
                    if task_info.get("subtasks"):
                        record["agent_outputs"][agent_key]["assigned_subtasks"] = task_info["subtasks"]

        if "agent_outputs" in update:
            for agent_key, agent_data in update["agent_outputs"].items():
                record["agent_outputs"][agent_key] = agent_data

        if "search_logs" in update and update["search_logs"]:
            record["search_logs"].extend(update["search_logs"])

        if "progress_events" in update and update["progress_events"]:
            record["progress_events"].extend(update["progress_events"])

        if "errors" in update and update["errors"]:
            record["errors"].extend(update["errors"])

    def _record_rate_limit_event(self, run_id: str, message: str) -> None:
        record = self.runs.get(run_id)
        if not record:
            return
        now = _now_iso()
        record["updated_at"] = now
        record["progress_events"].append(
            {
                "stage": record.get("current_stage", "rate_limit_wait"),
                "message": message,
                "timestamp": now,
            }
        )

    async def start_research(self, request: ResearchQueryRequest) -> ResearchRunResponse:
        """Validate prerequisites, register a run, and start the LangGraph pipeline asynchronously."""
        if not self.settings.has_valid_groq_key:
            raise MissingAPIKeyError(
                "GROQ_API_KEY is not configured.",
                details="Copy .env.example to .env and set GROQ_API_KEY from https://console.groq.com/ before starting research.",
            )

        run_id = uuid.uuid4().hex[:12]
        record = self._create_initial_record(run_id, request)
        self.runs[run_id] = record

        task = asyncio.create_task(self._execute_run(run_id))
        self.tasks[run_id] = task
        return ResearchRunResponse(**record)

    async def _execute_run(self, run_id: str) -> None:
        record = self.runs[run_id]
        record["status"] = "running"
        record["current_stage"] = "research_planning"
        record["updated_at"] = _now_iso()

        llm_client = GroqLLMClient(self.settings)
        if hasattr(llm_client, "_on_rate_limit"):
            llm_client._on_rate_limit = lambda msg: self._record_rate_limit_event(run_id, msg)
        searxng_client = SearXNGClient(self.settings)

        workflow = build_research_workflow(
            llm_client=llm_client,
            searxng_client=searxng_client,
            on_state_update=lambda upd: self._apply_live_update(run_id, upd),
        )

        initial_state = {
            "run_id": run_id,
            "query": record["query"],
            "iteration": 0,
            "max_iterations": record["max_iterations"],
            "author_details": record["author_details"],
            "agent_outputs": {},
            "raw_sources": [],
            "search_logs": [],
            "progress_events": [],
            "errors": [],
        }

        try:
            final_state = await workflow.ainvoke(initial_state)
            record["status"] = "completed"
            record["current_stage"] = "completed"
            record["updated_at"] = _now_iso()
            # Ensure final state fields are synchronized
            for key in [
                "iteration",
                "research_plan",
                "agent_outputs",
                "sources",
                "reflection",
                "gap_analysis",
                "synthesized_report",
                "ieee_paper",
            ]:
                if key in final_state:
                    record[key] = final_state[key]
            record["progress_events"].append(
                {
                    "stage": "completed",
                    "message": "Research workflow and IEEE paper generation completed successfully.",
                    "timestamp": _now_iso(),
                }
            )
        except ResearchAssistantError as exc:
            err_msg = f"{exc.message}" + (f" ({exc.details})" if exc.details else "")
            self._mark_failed(record, err_msg)
        except Exception as exc:
            self._mark_failed(record, f"Workflow failed unexpectedly: {exc}")

    def _mark_failed(self, record: Dict[str, Any], error_message: str) -> None:
        record["status"] = "failed"
        record["current_stage"] = "failed"
        record["updated_at"] = _now_iso()
        record["errors"].append(error_message)
        for agent_data in record["agent_outputs"].values():
            if agent_data["status"] == "running":
                agent_data["status"] = "failed"
                agent_data["error"] = error_message
        record["progress_events"].append(
            {
                "stage": "failed",
                "message": error_message,
                "timestamp": _now_iso(),
            }
        )

    def get_run(self, run_id: str) -> ResearchRunResponse:
        record = self.runs.get(run_id)
        if not record:
            raise RunNotFoundError(f"Research run '{run_id}' was not found.")
        return ResearchRunResponse(**record)

    def list_runs(self) -> List[ResearchRunSummary]:
        ordered = sorted(self.runs.values(), key=lambda r: r["created_at"], reverse=True)
        summaries: List[ResearchRunSummary] = []
        for r in ordered:
            paper = r.get("ieee_paper") or {}
            summaries.append(
                ResearchRunSummary(
                    run_id=r["run_id"],
                    query=r["query"],
                    status=r["status"],
                    current_stage=r["current_stage"],
                    sources_count=len(r.get("sources") or []),
                    created_at=r["created_at"],
                    paper_title=paper.get("paper_title"),
                )
            )
        return summaries

    def update_ieee_paper(self, run_id: str, payload: IEEEUpdateRequest) -> IEEEPaper:
        record = self.runs.get(run_id)
        if not record:
            raise RunNotFoundError(f"Research run '{run_id}' was not found.")
        if not record.get("ieee_paper"):
            raise ResearchAssistantError("IEEE paper has not been generated for this run yet.")

        updated = apply_ieee_edits(
            existing_paper=record["ieee_paper"],
            edits=payload.model_dump(),
            sources=record.get("sources") or [],
        )
        record["ieee_paper"] = updated
        record["author_details"] = payload.author_details.model_dump()
        record["updated_at"] = _now_iso()
        return IEEEPaper(**updated)

    async def regenerate_ieee_paper(self, run_id: str, author_details: AuthorDetails) -> IEEEPaper:
        record = self.runs.get(run_id)
        if not record:
            raise RunNotFoundError(f"Research run '{run_id}' was not found.")
        if not record.get("synthesized_report"):
            raise ResearchAssistantError("Synthesized report is not available yet for regeneration.")

        llm_client = GroqLLMClient(self.settings)
        regenerated = await generate_ieee_paper(
            query=record["query"],
            synthesized_report=record["synthesized_report"],
            agent_outputs=record.get("agent_outputs") or {},
            reflection=record.get("reflection") or {},
            gap_analysis=record.get("gap_analysis") or {},
            sources=record.get("sources") or [],
            author_details=author_details.model_dump(),
            llm=llm_client,
        )
        record["ieee_paper"] = regenerated
        record["author_details"] = author_details.model_dump()
        record["updated_at"] = _now_iso()
        return IEEEPaper(**regenerated)
