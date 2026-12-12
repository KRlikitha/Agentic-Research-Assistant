"""Pydantic schemas for API requests, responses, and workflow data structures."""

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


AgentKey = Literal["background", "literature", "technical", "analysis"]
RunStatus = Literal["queued", "running", "completed", "failed"]


class AuthorDetails(BaseModel):
    """Editable IEEE paper author block."""

    name: str = "Research Author"
    department: str = "Department of Computer Science and Engineering"
    institution: str = "University / Research Institute"
    city_country: str = "City, Country"
    email: str = "author@institution.edu"


class ResearchQueryRequest(BaseModel):
    """Request payload to start a new research run."""

    query: str = Field(..., min_length=5, max_length=1500)
    max_iterations: Optional[int] = Field(default=None, ge=1, le=3)
    author_details: Optional[AuthorDetails] = None

    @field_validator("query")
    @classmethod
    def validate_query_content(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if len(cleaned) < 5:
            raise ValueError("Research query must contain at least 5 non-whitespace characters.")
        if len(cleaned.split()) < 2:
            raise ValueError("Please enter a descriptive research topic or question (at least 2 words).")
        return cleaned


class SourceItem(BaseModel):
    """Normalized, deduplicated web source retrieved via SearXNG."""

    id: int
    title: str
    url: str
    domain: str
    snippet: str = ""
    extracted_text: str = ""
    published_date: str = "n.d."
    author: str = "Unavailable"
    engines: List[str] = Field(default_factory=list)
    agent_owners: List[str] = Field(default_factory=list)
    access_status: Literal["extracted", "snippet_only", "inaccessible"] = "snippet_only"
    fetch_error: Optional[str] = None


class SearchLogEntry(BaseModel):
    """Audit trail entry for a SearXNG search query."""

    agent: str
    query: str
    result_count: int
    status: Literal["success", "empty", "error"]
    error: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class AgentTaskAssignment(BaseModel):
    """Subtasks and search queries assigned to a specialized agent."""

    agent: AgentKey
    role_title: str
    subtasks: List[str] = Field(default_factory=list)
    search_queries: List[str] = Field(default_factory=list)


class ResearchPlan(BaseModel):
    """Structured research plan produced by Module 3."""

    objective: str
    key_themes: List[str] = Field(default_factory=list)
    assignments: List[AgentTaskAssignment] = Field(default_factory=list)


class AgentExecutionOutput(BaseModel):
    """Result produced by a single specialized research agent."""

    agent: AgentKey
    role_title: str
    status: Literal["pending", "running", "completed", "failed"] = "pending"
    assigned_subtasks: List[str] = Field(default_factory=list)
    search_queries_executed: List[str] = Field(default_factory=list)
    summary: str = ""
    key_findings: List[str] = Field(default_factory=list)
    cited_urls: List[str] = Field(default_factory=list)
    sources_collected_count: int = 0
    error: Optional[str] = None


class ReflectionResult(BaseModel):
    """Output from Module 6: Reflection."""

    completeness_score: int = Field(default=0, ge=0, le=100)
    overall_assessment: str = ""
    weak_or_incomplete_findings: List[str] = Field(default_factory=list)
    repetitive_information: List[str] = Field(default_factory=list)
    contradictions: List[str] = Field(default_factory=list)
    requires_additional_research: bool = False


class GapAnalysisResult(BaseModel):
    """Output from Module 7: Gap Analysis."""

    missing_aspects: List[str] = Field(default_factory=list)
    insufficient_subtasks: List[str] = Field(default_factory=list)
    follow_up_queries: Dict[str, List[str]] = Field(default_factory=dict)
    should_continue: bool = False
    decision_reason: str = ""


class SynthesizedReport(BaseModel):
    """Output from Module 8: Report Synthesis."""

    title: str
    executive_summary: str
    introduction: str
    literature_overview: str
    technical_findings: str
    comparative_analysis: str
    challenges_and_limitations: str
    future_directions: str
    conclusion: str
    key_takeaways: List[str] = Field(default_factory=list)


class IEEESection(BaseModel):
    """A single numbered IEEE paper section."""

    heading: str
    content: str


class IEEETableData(BaseModel):
    """Structured table derived strictly from retrieved run findings."""

    caption: str
    headers: List[str]
    rows: List[List[str]]


class IEEEPaper(BaseModel):
    """Complete IEEE academic paper output."""

    paper_title: str
    author_details: AuthorDetails = Field(default_factory=AuthorDetails)
    abstract: str
    keywords: List[str] = Field(default_factory=list)
    sections: List[IEEESection] = Field(default_factory=list)
    summary_table: Optional[IEEETableData] = None
    references: List[str] = Field(default_factory=list)
    citation_warnings: List[str] = Field(default_factory=list)


class ProgressEvent(BaseModel):
    """Timestamped workflow milestone for the Research Workspace UI."""

    stage: str
    message: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ResearchRunResponse(BaseModel):
    """Full state representation of a research run returned via REST API."""

    run_id: str
    query: str
    status: RunStatus
    current_stage: str
    iteration: int = 0
    max_iterations: int = 2
    created_at: str
    updated_at: str
    research_plan: Optional[ResearchPlan] = None
    agent_outputs: Dict[str, AgentExecutionOutput] = Field(default_factory=dict)
    search_logs: List[SearchLogEntry] = Field(default_factory=list)
    sources: List[SourceItem] = Field(default_factory=list)
    reflection: Optional[ReflectionResult] = None
    gap_analysis: Optional[GapAnalysisResult] = None
    synthesized_report: Optional[SynthesizedReport] = None
    ieee_paper: Optional[IEEEPaper] = None
    progress_events: List[ProgressEvent] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


class ResearchRunSummary(BaseModel):
    """Compact summary item for dashboard research history."""

    run_id: str
    query: str
    status: RunStatus
    current_stage: str
    sources_count: int
    created_at: str
    paper_title: Optional[str] = None


class IEEEUpdateRequest(BaseModel):
    """Request payload for editing IEEE paper content and author metadata."""

    paper_title: str = Field(..., min_length=3, max_length=300)
    author_details: AuthorDetails
    abstract: str = Field(..., min_length=10)
    keywords: List[str] = Field(default_factory=list)
    sections: List[IEEESection] = Field(..., min_length=8)


class HealthStatusResponse(BaseModel):
    """System health check response."""

    status: str
    app_name: str
    groq_configured: bool
    groq_model: str
    searxng_url: str
    searxng_reachable: bool
    searxng_error: Optional[str] = None
