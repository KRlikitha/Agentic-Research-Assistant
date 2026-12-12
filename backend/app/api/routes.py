"""REST API route definitions."""

from typing import List

from fastapi import APIRouter, Depends, Request

from app.config import Settings, get_settings
from app.models.schemas import (
    AuthorDetails,
    HealthStatusResponse,
    IEEEPaper,
    IEEEUpdateRequest,
    ResearchQueryRequest,
    ResearchRunResponse,
    ResearchRunSummary,
)
from app.services.run_manager import RunManager
from app.services.searxng_client import SearXNGClient


router = APIRouter(prefix="/api", tags=["research"])


def get_run_manager(request: Request) -> RunManager:
    return request.app.state.run_manager


@router.get("/health", response_model=HealthStatusResponse)
async def health_check(request: Request) -> HealthStatusResponse:
    """Report backend readiness, Groq credential status, and SearXNG reachability."""
    settings = getattr(request.app.state, "settings", None) or get_settings()
    searxng = SearXNGClient(settings)
    reachable, searxng_err = await searxng.check_health()
    return HealthStatusResponse(
        status="ok",
        app_name=settings.app_name,
        groq_configured=settings.has_valid_groq_key,
        groq_model=settings.groq_model,
        searxng_url=settings.searxng_url,
        searxng_reachable=reachable,
        searxng_error=searxng_err,
    )


@router.post("/research", response_model=ResearchRunResponse, status_code=202)
async def start_research(
    payload: ResearchQueryRequest,
    manager: RunManager = Depends(get_run_manager),
) -> ResearchRunResponse:
    """Start a new multi-agent LangGraph research run."""
    return await manager.start_research(payload)


@router.get("/research", response_model=List[ResearchRunSummary])
async def list_research_runs(
    manager: RunManager = Depends(get_run_manager),
) -> List[ResearchRunSummary]:
    """Return recent research runs for the dashboard history panel."""
    return manager.list_runs()


@router.get("/research/{run_id}", response_model=ResearchRunResponse)
async def get_research_run(
    run_id: str,
    manager: RunManager = Depends(get_run_manager),
) -> ResearchRunResponse:
    """Poll full live progress, agent outputs, sources, and IEEE paper for a run."""
    return manager.get_run(run_id)


@router.put("/research/{run_id}/ieee", response_model=IEEEPaper)
async def update_ieee_paper(
    run_id: str,
    payload: IEEEUpdateRequest,
    manager: RunManager = Depends(get_run_manager),
) -> IEEEPaper:
    """Save user edits to IEEE paper content and author details."""
    return manager.update_ieee_paper(run_id, payload)


@router.post("/research/{run_id}/ieee/regenerate", response_model=IEEEPaper)
async def regenerate_ieee_paper(
    run_id: str,
    author_details: AuthorDetails,
    manager: RunManager = Depends(get_run_manager),
) -> IEEEPaper:
    """Regenerate the IEEE paper from the synthesized report with updated author metadata."""
    return await manager.regenerate_ieee_paper(run_id, author_details)
