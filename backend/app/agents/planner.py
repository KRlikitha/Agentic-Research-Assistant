"""Module 3: Research Planning and Task Assignment."""

from typing import Any, Dict, List

from app.services.groq_client import GroqLLMClient, resolve_stage_max_tokens


AGENT_ROLES: Dict[str, str] = {
    "background": "Background Research Agent",
    "literature": "Literature Research Agent",
    "technical": "Technical Research Agent",
    "analysis": "Analysis Agent",
}


async def generate_research_plan(query: str, llm: GroqLLMClient) -> Dict[str, Any]:
    """Analyze the user's query and decompose it into subtasks for the 4 specialized agents."""
    system_prompt = (
        "You are the Research Planner in an Agentic Research Assistant.\n"
        "Decompose the query into non-overlapping subtasks and web search queries for 4 agents:\n"
        "1. background: core concepts, definitions, taxonomy, history.\n"
        "2. literature: prior work, academic studies, state-of-the-art.\n"
        "3. technical: architectures, algorithms, methods, applications.\n"
        "4. analysis: comparisons, trade-offs, limitations, future scope.\n\n"
        "Be concise: max 3 key themes, 2 short subtasks (<=12 words each), and 2 short search queries (<=6 words each) per agent.\n"
        "Return JSON:\n"
        "{\n"
        '  "objective": "1-sentence research goal",\n'
        '  "key_themes": ["theme 1", "theme 2", "theme 3"],\n'
        '  "assignments": [\n'
        '    {"agent": "background", "subtasks": ["..."], "search_queries": ["..."]},\n'
        '    {"agent": "literature", "subtasks": ["..."], "search_queries": ["..."]},\n'
        '    {"agent": "technical", "subtasks": ["..."], "search_queries": ["..."]},\n'
        '    {"agent": "analysis", "subtasks": ["..."], "search_queries": ["..."]}\n'
        "  ]\n"
        "}"
    )
    user_prompt = f"Research Query: {query}\nReturn a compact, non-overlapping research plan."

    max_tokens = resolve_stage_max_tokens(llm, "planner", 350)

    def _validate_plan(parsed: Dict[str, Any]) -> tuple[bool, str]:
        if not str(parsed.get("objective") or "").strip():
            return False, "Missing non-empty 'objective'."
        assignments = parsed.get("assignments")
        if not isinstance(assignments, list) or not assignments:
            return False, "'assignments' must be a non-empty list."
        return True, ""

    raw_plan = await llm.complete_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        required_keys=["objective", "assignments"],
        schema_validator=_validate_plan,
        stage_name="research_planning",
    )

    objective = str(raw_plan.get("objective") or f"Investigate and synthesize research on: {query}").strip()
    key_themes = [str(t).strip() for t in (raw_plan.get("key_themes") or []) if str(t).strip()]
    if not key_themes:
        key_themes = [query]

    raw_assignments = raw_plan.get("assignments") or []
    by_agent: Dict[str, Dict[str, Any]] = {}
    for item in raw_assignments:
        if not isinstance(item, dict):
            continue
        agent_key = str(item.get("agent") or "").strip().lower()
        if agent_key in AGENT_ROLES:
            subtasks = [str(s).strip() for s in (item.get("subtasks") or []) if str(s).strip()]
            queries = [str(q).strip() for q in (item.get("search_queries") or []) if str(q).strip()]
            by_agent[agent_key] = {
                "agent": agent_key,
                "role_title": AGENT_ROLES[agent_key],
                "subtasks": subtasks[:4],
                "search_queries": queries[:3],
            }

    # Ensure all 4 specialized agents always have concrete tasks and queries
    default_templates = {
        "background": (
            [f"Define core concepts and foundational principles of {query}"],
            [f"{query} fundamental concepts overview", f"{query} history and background"],
        ),
        "literature": (
            [f"Survey existing research, studies, and prior approaches for {query}"],
            [f"{query} literature review survey paper", f"{query} recent research developments"],
        ),
        "technical": (
            [f"Analyze technical architectures, methods, and applications of {query}"],
            [f"{query} architecture methodology implementation", f"{query} technical applications"],
        ),
        "analysis": (
            [f"Evaluate challenges, limitations, comparisons, and future scope of {query}"],
            [f"{query} challenges limitations comparison", f"{query} future directions open problems"],
        ),
    }

    normalized_assignments: List[Dict[str, Any]] = []
    for agent_key, role_title in AGENT_ROLES.items():
        entry = by_agent.get(agent_key)
        default_subtasks, default_queries = default_templates[agent_key]
        if not entry:
            entry = {
                "agent": agent_key,
                "role_title": role_title,
                "subtasks": default_subtasks,
                "search_queries": default_queries,
            }
        else:
            if not entry["subtasks"]:
                entry["subtasks"] = default_subtasks
            if not entry["search_queries"]:
                entry["search_queries"] = default_queries
        normalized_assignments.append(entry)

    return {
        "objective": objective,
        "key_themes": key_themes[:6],
        "assignments": normalized_assignments,
    }
