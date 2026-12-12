"""Dedicated IEEE Research Paper Generation & Citation Integrity Module."""

import re
from typing import Any, Dict, List, Optional, Tuple

from app.agents.synthesizer import format_numbered_sources_catalog, sanitize_citations
from app.errors import IEEEFormattingError
from app.services.groq_client import GroqLLMClient, resolve_stage_max_tokens


REQUIRED_IEEE_HEADINGS = [
    "I. Introduction",
    "II. Related Work / Literature Review",
    "III. Research Methodology",
    "IV. Technical Analysis",
    "V. Results and Discussion",
    "VI. Challenges and Limitations",
    "VII. Future Scope",
    "VIII. Conclusion",
]


def format_ieee_reference_entry(source: Dict[str, Any]) -> str:
    """Format a retrieved source into an IEEE-style reference without inventing missing metadata."""
    sid = source["id"]
    author = source.get("author") or "Unavailable"
    title = (source.get("title") or "Untitled Source").strip()
    domain = (source.get("domain") or "Unknown source").strip()
    pub_date = (source.get("published_date") or "n.d.").strip()
    url = (source.get("url") or "").strip()
    access_status = source.get("access_status", "snippet_only")

    author_part = author if author != "Unavailable" else "Author(s) unavailable"
    date_part = pub_date if pub_date and pub_date != "n.d." else "date unavailable"
    availability_note = "snippet only; full page inaccessible" if access_status != "extracted" else "full text extracted"

    return (
        f"[{sid}] {author_part}, \"{title},\" {domain} (publication details unavailable; {date_part}; {availability_note}). "
        f"[Online]. Available: {url}"
    )


def build_ieee_references(sources: List[Dict[str, Any]]) -> List[str]:
    """Generate the ordered IEEE numbered reference list strictly from retrieved sources."""
    return [format_ieee_reference_entry(src) for src in sources]


def extract_cited_numbers(sections: List[Dict[str, str]]) -> List[int]:
    """Extract all unique [n] citation numbers used across paper sections."""
    cited: set[int] = set()
    for sec in sections:
        content = sec.get("content", "")
        for match in re.finditer(r"\[(\d+(?:\s*,\s*\d+)*)\]", content):
            for token in match.group(1).split(","):
                token = token.strip()
                if token.isdigit():
                    cited.add(int(token))
    return sorted(cited)


def validate_citation_consistency(
    sections: List[Dict[str, str]],
    sources: List[Dict[str, Any]],
) -> List[str]:
    """Verify in-text citations match retrieved sources and surface honest metadata notices."""
    warnings: List[str] = []
    max_id = len(sources)
    cited = extract_cited_numbers(sections)

    if max_id == 0:
        warnings.append("No external web sources were retrieved; the IEEE paper contains no external references.")
        return warnings

    out_of_range = [num for num in cited if num < 1 or num > max_id]
    if out_of_range:
        warnings.append(f"Removed or detected out-of-range citation indices: {out_of_range}.")

    if not cited:
        warnings.append("No inline [n] citations were detected in the generated IEEE sections.")

    incomplete_meta_count = sum(
        1 for s in sources if (s.get("author") == "Unavailable" or s.get("published_date") == "n.d.")
    )
    if incomplete_meta_count > 0:
        warnings.append(
            f"{incomplete_meta_count} of {max_id} retrieved web source(s) lacked complete author or publication date metadata; "
            "unavailable fields are explicitly marked rather than fabricated."
        )

    return warnings


def build_agent_coverage_table(
    agent_outputs: Dict[str, Dict[str, Any]],
    sources: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build a factual Table I summarizing multi-agent research coverage from actual run data."""
    rows: List[List[str]] = []
    for key in ["background", "literature", "technical", "analysis"]:
        out = agent_outputs.get(key) or {}
        role = out.get("role_title") or key.title()
        queries_count = str(len(out.get("search_queries_executed") or []))
        sources_count = str(out.get("sources_collected_count", 0))
        findings_count = str(len(out.get("key_findings") or []))
        status = str(out.get("status", "completed")).title()
        rows.append([role, queries_count, sources_count, findings_count, status])

    extracted_count = sum(1 for s in sources if s.get("access_status") == "extracted")
    rows.append(
        [
            "Consolidated Corpus",
            "-",
            f"{len(sources)} unique ({extracted_count} full-text)",
            "-",
            "Verified",
        ]
    )

    return {
        "caption": "TABLE I: MULTI-AGENT RESEARCH EXECUTION AND SOURCE COVERAGE SUMMARY",
        "headers": ["Research Agent", "Queries", "Sources", "Key Findings", "Status"],
        "rows": rows,
    }


def _match_ieee_sections(
    raw_sections: Any,
    max_source_id: int,
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Map raw LLM section list onto the 8 required IEEE headings and report any missing ones."""
    section_map: Dict[str, str] = {}
    if isinstance(raw_sections, list):
        for item in raw_sections:
            if isinstance(item, dict) and item.get("heading") and item.get("content"):
                heading = str(item["heading"]).strip()
                content = sanitize_citations(str(item["content"]).strip(), max_source_id)
                if content:
                    section_map[heading.lower()] = content

    normalized_sections: List[Dict[str, str]] = []
    missing_headings: List[str] = []
    for required_heading in REQUIRED_IEEE_HEADINGS:
        matched_content = section_map.get(required_heading.lower())
        if not matched_content:
            short_key = required_heading.split(".", 1)[-1].strip().lower()
            for k, v in section_map.items():
                if short_key in k:
                    matched_content = v
                    break
        if matched_content:
            normalized_sections.append({"heading": required_heading, "content": matched_content})
        else:
            missing_headings.append(required_heading)

    return normalized_sections, missing_headings


async def generate_ieee_paper(
    query: str,
    synthesized_report: Dict[str, Any],
    agent_outputs: Dict[str, Dict[str, Any]],
    reflection: Dict[str, Any],
    gap_analysis: Dict[str, Any],
    sources: List[Dict[str, Any]],
    author_details: Optional[Dict[str, Any]],
    llm: GroqLLMClient,
) -> Dict[str, Any]:
    """Format synthesized findings into a structured, citation-verified IEEE academic paper."""
    max_source_id = len(sources)
    source_catalog = format_numbered_sources_catalog(sources, max_excerpt_chars=120, max_full_sources=10)

    citation_instruction = (
        f"Use IEEE numbered citations [1] through [{max_source_id}] matching the verified sources below. "
        f"NEVER cite numbers outside 1..{max_source_id}. NEVER invent authors, journals, DOIs, URLs, or dates."
        if max_source_id > 0
        else "Zero external sources were retrieved. Do NOT include any [n] citations."
    )

    system_prompt = (
        "You are an IEEE Academic Paper Formatting Engine.\n"
        "Format the synthesized report into a formal IEEE manuscript.\n"
        f"{citation_instruction}\n\n"
        "Be concise: 70-100 word abstract, 5 keywords, and 1-2 crisp formal sentences (<=30 words) per section I-VIII.\n"
        "Output minified single-line JSON (no indentation or extra newlines) with all 8 sections:\n"
        "{\n"
        '  "paper_title": "Formal IEEE paper title",\n'
        '  "abstract": "Concise IEEE abstract",\n'
        '  "keywords": ["Keyword 1", "Keyword 2", "Keyword 3", "Keyword 4", "Keyword 5"],\n'
        '  "sections": [\n'
        '    {"heading": "I. Introduction", "content": "..."},\n'
        '    {"heading": "II. Related Work / Literature Review", "content": "..."},\n'
        '    {"heading": "III. Research Methodology", "content": "..."},\n'
        '    {"heading": "IV. Technical Analysis", "content": "..."},\n'
        '    {"heading": "V. Results and Discussion", "content": "..."},\n'
        '    {"heading": "VI. Challenges and Limitations", "content": "..."},\n'
        '    {"heading": "VII. Future Scope", "content": "..."},\n'
        '    {"heading": "VIII. Conclusion", "content": "..."}\n'
        "  ]\n"
        "}\n"
        "In 'III. Research Methodology', describe the LangGraph + SearXNG + Reflection + Gap Analysis pipeline. "
        "Reference Table I in 'V. Results and Discussion'."
    )

    report_summary = "\n".join(
        f"- {k}: {str(synthesized_report.get(k, ''))[:280]}"
        for k in [
            "title",
            "executive_summary",
            "introduction",
            "literature_overview",
            "technical_findings",
            "comparative_analysis",
            "challenges_and_limitations",
            "future_directions",
            "conclusion",
        ]
        if synthesized_report.get(k)
    )
    user_prompt = (
        f"Research Query: {query}\n"
        f"Reflection Score: {reflection.get('completeness_score', 'N/A')}/100 | "
        f"Gaps: {(gap_analysis.get('missing_aspects') or [])[:3]}\n\n"
        f"Synthesized Report:\n{report_summary}\n\n"
        f"Verified Sources:\n{source_catalog}"
    )

    max_tokens = resolve_stage_max_tokens(llm, "ieee", 850)

    def _validate_ieee_schema(parsed_obj: Dict[str, Any]) -> Tuple[bool, str]:
        if not str(parsed_obj.get("paper_title") or "").strip():
            return False, "Missing non-empty 'paper_title'."
        if not str(parsed_obj.get("abstract") or "").strip():
            return False, "Missing non-empty 'abstract'."
        raw_secs = parsed_obj.get("sections")
        if not isinstance(raw_secs, list) or not raw_secs:
            return False, "'sections' must be a non-empty list of 8 IEEE section objects."
        _, missing = _match_ieee_sections(raw_secs, max_source_id)
        if missing:
            return False, f"Incomplete IEEE paper: missing section(s): {', '.join(missing)}"
        return True, ""

    parsed = await llm.complete_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
        required_keys=["paper_title", "abstract", "sections"],
        schema_validator=_validate_ieee_schema,
        stage_name="ieee_formatting",
    )

    paper_title = str(parsed.get("paper_title") or "").strip()
    abstract = sanitize_citations(str(parsed.get("abstract") or "").strip(), max_source_id)
    keywords = [str(k).strip() for k in (parsed.get("keywords") or []) if str(k).strip()]
    if not keywords:
        keywords = ["Agentic AI", "Multi-Agent Systems", "Knowledge Synthesis", "IEEE Format"]

    normalized_sections, missing_headings = _match_ieee_sections(parsed.get("sections"), max_source_id)

    if not paper_title or not abstract or missing_headings or len(normalized_sections) != 8:
        raise IEEEFormattingError(
            "IEEE paper generation produced an incomplete manuscript.",
            details=f"Missing sections: {missing_headings or 'none'}; abstract_present={bool(abstract)}",
        )

    references = build_ieee_references(sources)
    warnings = validate_citation_consistency(normalized_sections, sources)
    summary_table = build_agent_coverage_table(agent_outputs, sources)

    default_author = {
        "name": "Research Author",
        "department": "Department of Computer Science and Engineering",
        "institution": "University / Research Institute",
        "city_country": "City, Country",
        "email": "author@institution.edu",
    }
    if author_details:
        default_author.update({k: v for k, v in author_details.items() if v is not None})

    return {
        "paper_title": paper_title,
        "author_details": default_author,
        "abstract": abstract,
        "keywords": keywords[:8],
        "sections": normalized_sections,
        "summary_table": summary_table,
        "references": references,
        "citation_warnings": warnings,
    }


def apply_ieee_edits(
    existing_paper: Dict[str, Any],
    edits: Dict[str, Any],
    sources: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Apply user edits to IEEE paper content/author details while preserving citation consistency."""
    max_source_id = len(sources)
    sanitized_sections = [
        {
            "heading": str(sec["heading"]).strip(),
            "content": sanitize_citations(str(sec["content"]).strip(), max_source_id),
        }
        for sec in edits["sections"]
    ]
    references = build_ieee_references(sources)
    warnings = validate_citation_consistency(sanitized_sections, sources)

    return {
        "paper_title": str(edits["paper_title"]).strip(),
        "author_details": edits["author_details"],
        "abstract": sanitize_citations(str(edits["abstract"]).strip(), max_source_id),
        "keywords": [str(k).strip() for k in edits.get("keywords", []) if str(k).strip()],
        "sections": sanitized_sections,
        "summary_table": existing_paper.get("summary_table"),
        "references": references,
        "citation_warnings": warnings,
    }
