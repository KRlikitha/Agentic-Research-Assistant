"""Module 8: Report Synthesis with Verified Citation Mapping."""

import re
from typing import Any, Dict, List, Tuple

from app.services.groq_client import GroqLLMClient, resolve_stage_max_tokens


def sanitize_citations(text: str, max_source_id: int) -> str:
    """Ensure every [n] citation in text refers to an existing source ID in 1..max_source_id."""
    if not text:
        return ""

    def _replace(match: re.Match) -> str:
        raw_nums = match.group(1)
        valid_nums = []
        for token in raw_nums.split(","):
            token = token.strip()
            if token.isdigit():
                num = int(token)
                if 1 <= num <= max_source_id:
                    valid_nums.append(str(num))
        if not valid_nums:
            return ""
        return "[" + ", ".join(valid_nums) + "]"

    # Match bracketed numeric citations like [1] or [1, 3]
    cleaned = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", _replace, text)
    # Clean extra spaces left if an invalid citation was removed
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned)
    return cleaned.strip()


def format_numbered_sources_catalog(
    sources: List[Dict[str, Any]],
    max_excerpt_chars: int = 450,
    max_full_sources: int = 14,
) -> str:
    """Create a numbered catalog of verified sources for synthesis and IEEE generation."""
    if not sources:
        return "NO VERIFIED WEB SOURCES WERE RETRIEVED."

    lines: List[str] = []
    for idx, src in enumerate(sources):
        base_line = (
            f"[{src['id']}] {src.get('title', 'Untitled')} | {src.get('domain', '')} | "
            f"{src.get('author', 'Unavailable')} | {src.get('published_date', 'n.d.')} | {src.get('url', '')}"
        )
        if idx < max_full_sources and max_excerpt_chars > 0:
            excerpt = (src.get("extracted_text") or src.get("snippet") or "")[:max_excerpt_chars]
            lines.append(f"{base_line}\n    Evidence: {excerpt}")
        else:
            lines.append(base_line)
    return "\n".join(lines)


async def synthesize_report(
    query: str,
    research_plan: Dict[str, Any],
    agent_outputs: Dict[str, Dict[str, Any]],
    reflection: Dict[str, Any],
    gap_analysis: Dict[str, Any],
    sources: List[Dict[str, Any]],
    llm: GroqLLMClient,
) -> Dict[str, Any]:
    """Combine outputs from all agents into a cohesive, de-duplicated academic report."""
    source_catalog = format_numbered_sources_catalog(sources, max_excerpt_chars=450, max_full_sources=14)
    max_source_id = len(sources)

    agent_blocks = []
    for key in ["background", "literature", "technical", "analysis"]:
        out = agent_outputs.get(key) or {}
        findings = [str(f)[:140] for f in (out.get("key_findings") or ["None"])[:5]]
        agent_blocks.append(
            f"## {out.get('role_title', key)} ({out.get('status', 'completed')})\n"
            f"Summary: {str(out.get('summary', ''))[:600]}\n"
            f"Findings: " + "; ".join(findings)
        )

    citation_rule = (
        f"Valid citation indices are strictly [1] through [{max_source_id}]. "
        if max_source_id > 0
        else "No external web sources were retrieved; do NOT include any [n] numeric citations."
    )

    system_prompt = (
        "You are the Report Synthesis Module of an Agentic Research Assistant.\n"
        "Combine findings from the specialized agents into a formal, non-duplicative academic report "
        "grounded strictly in the numbered source catalog.\n"
        f"CITATION RULE: {citation_rule} Never invent citations, authors, URLs, or dates.\n\n"
        "Be concise: 1-2 crisp academic sentences (<=35 words) per section and 3 key_takeaways (<=15 words each).\n"
        "Return JSON:\n"
        "{\n"
        '  "title": "Formal academic report title",\n'
        '  "executive_summary": "Concise synthesis overview [n]",\n'
        '  "introduction": "Background and scope [n]",\n'
        '  "literature_overview": "Prior studies and state-of-the-art [n]",\n'
        '  "technical_findings": "Architectures, methods, and applications [n]",\n'
        '  "comparative_analysis": "Comparisons, metrics, and trade-offs [n]",\n'
        '  "challenges_and_limitations": "Challenges, constraints, and evidence gaps",\n'
        '  "future_directions": "Future research directions",\n'
        '  "conclusion": "Concluding synthesis",\n'
        '  "key_takeaways": ["takeaway 1", "takeaway 2", "takeaway 3"]\n'
        "}"
    )

    user_prompt = (
        f"Research Topic: {query}\n"
        f"Objective: {str(research_plan.get('objective', ''))[:200]}\n"
        f"Reflection: {str(reflection.get('overall_assessment', ''))[:250]}\n"
        f"Gaps: {(gap_analysis.get('missing_aspects') or [])[:4]}\n\n"
        "=== AGENT OUTPUTS ===\n"
        + "\n".join(agent_blocks)
        + "\n\n=== VERIFIED SOURCES ===\n"
        + source_catalog
    )

    max_tokens = resolve_stage_max_tokens(llm, "synthesis", 600)
    core_sections = [
        "executive_summary",
        "introduction",
        "literature_overview",
        "technical_findings",
        "comparative_analysis",
        "challenges_and_limitations",
        "future_directions",
        "conclusion",
    ]

    def _validate_synthesis(parsed_obj: Dict[str, Any]) -> Tuple[bool, str]:
        if not str(parsed_obj.get("title") or "").strip():
            return False, "Missing non-empty 'title'."
        present = sum(1 for f in core_sections if str(parsed_obj.get(f) or "").strip())
        if present < 5:
            return False, f"Incomplete report synthesis: only {present}/8 core sections populated."
        return True, ""

    parsed = await llm.complete_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        required_keys=["title", "executive_summary", "introduction", "conclusion"],
        schema_validator=_validate_synthesis,
        stage_name="report_synthesis",
    )

    fields = [
        "executive_summary",
        "introduction",
        "literature_overview",
        "technical_findings",
        "comparative_analysis",
        "challenges_and_limitations",
        "future_directions",
        "conclusion",
    ]
    result: Dict[str, Any] = {
        "title": str(parsed.get("title") or f"Research Synthesis: {query}").strip(),
    }
    for field in fields:
        raw_val = str(parsed.get(field) or "").strip()
        result[field] = sanitize_citations(raw_val, max_source_id) if raw_val else "Information unavailable from retrieved sources."

    result["key_takeaways"] = [
        sanitize_citations(str(item).strip(), max_source_id)
        for item in (parsed.get("key_takeaways") or [])
        if str(item).strip()
    ]
    return result
