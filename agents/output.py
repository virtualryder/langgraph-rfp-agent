"""
Output Agent — assemble final annotated brief with citations and next steps.

Input:  all upstream state
Output: final_report_md, final_report_html, all_citations
"""

from datetime import datetime
from typing import Any

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

from graph.state import RFPState
from utils.citations import build_citation_list, format_citation_list_md
from prompts.output_prompt import OUTPUT_SYSTEM_PROMPT, FINAL_REPORT_PROMPT


def output_agent(state: RFPState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Assemble the final RFP Response Brief.

    Combines all agent outputs into a structured, citation-rich Markdown
    report ready for download and team distribution.
    """
    print("[Output Agent] Assembling final report...")

    metadata = state.get("rfp_metadata", {})
    compliance_items = state.get("compliance_items", [])
    response_outline = state.get("response_outline", [])
    win_themes = state.get("win_themes", [])
    risks = state.get("risks", [])
    exec_summary = state.get("draft_executive_summary", "")
    agency_background = state.get("agency_background", "")
    compliance_summary = state.get("compliance_summary", "")
    compliance_score = state.get("compliance_score", 0.0)
    go_no_go = state.get("go_no_go_recommendation", "unknown")
    rag_results = state.get("rag_results", [])
    web_results = state.get("web_results", [])
    scoring_results = state.get("scoring_results", {})
    reviewer_comments = state.get("reviewer_comments", "")

    # ── Build citations ───────────────────────────────────────────────────────
    all_citations = build_citation_list(rag_results, web_results)
    citations_md = format_citation_list_md(all_citations)

    # ── Format components for report prompt ───────────────────────────────────
    funding_min = metadata.get("funding_amount_min")
    funding_max = metadata.get("funding_amount_max")
    funding_range = (
        f"{funding_min:,.0f} – {funding_max:,.0f}" if funding_min and funding_max
        else str(funding_max or "TBD")
    )

    win_themes_formatted = "\n".join(f"{i+1}. {t}" for i, t in enumerate(win_themes)) or "Not yet defined"

    outline_formatted = _format_outline_for_report(response_outline)
    risks_formatted = _format_risks_for_report(risks)
    compliance_table = _format_compliance_table(compliance_items)
    scoring_section = _format_scoring_section(scoring_results)

    # ── Generate report via LLM ───────────────────────────────────────────────
    try:
        response = llm.invoke([
            SystemMessage(content=OUTPUT_SYSTEM_PROMPT),
            HumanMessage(content=FINAL_REPORT_PROMPT.format(
                title=metadata.get("title", "Unknown Opportunity"),
                issuing_agency=metadata.get("issuing_agency", "Unknown Agency"),
                solicitation_number=metadata.get("solicitation_number", "N/A"),
                deadline=metadata.get("deadline", "TBD"),
                funding_range=funding_range,
                compliance_score=compliance_score,
                go_no_go=go_no_go.upper(),
                compliance_summary=compliance_summary,
                agency_background=agency_background[:1500],
                win_themes_formatted=win_themes_formatted,
                outline_formatted=outline_formatted,
                executive_summary=exec_summary[:1500],
                risks_formatted=risks_formatted,
                all_citations=citations_md,
            )),
        ])
        llm_report = response.content.strip()
    except Exception as e:
        print(f"[Output Agent] LLM report generation error: {e}")
        llm_report = _fallback_report(metadata, compliance_items, response_outline)

    # ── Assemble complete Markdown report ─────────────────────────────────────
    final_md = _assemble_full_report(
        llm_report=llm_report,
        compliance_table=compliance_table,
        scoring_section=scoring_section,
        citations_md=citations_md,
        reviewer_comments=reviewer_comments,
        metadata=metadata,
    )

    # ── Convert to HTML ───────────────────────────────────────────────────────
    try:
        import markdown
        html_body = markdown.markdown(
            final_md,
            extensions=["tables", "fenced_code", "toc"]
        )
        final_html = _wrap_html(html_body, metadata.get("title", "RFP Response Brief"))
    except ImportError:
        final_html = f"<pre>{final_md}</pre>"

    print(f"[Output Agent] Report generated: {len(final_md)} chars.")

    return {
        "final_report_md": final_md,
        "final_report_html": final_html,
        "all_citations": all_citations,
        "current_node": "output_agent",
    }


def _format_outline_for_report(outline: list[dict]) -> str:
    if not outline:
        return "_No outline generated._"
    lines = []
    for section in outline:
        lines.append(f"**{section.get('section_number', '?')}. {section.get('title', 'Section')}** ({section.get('page_allocation', '?')} pages)")
        for point in section.get("key_points", [])[:3]:
            lines.append(f"   - {point}")
    return "\n".join(lines)


def _format_risks_for_report(risks: list[dict]) -> str:
    if not risks:
        return "_No risks identified._"
    return "\n".join(
        f"| {r.get('risk', 'Risk')} | {r.get('mitigation', 'TBD')} |"
        for r in risks
    )


def _format_compliance_table(compliance_items: list[dict]) -> str:
    if not compliance_items:
        return "_No compliance items checked._"
    rows = ["| Requirement | Status | Evidence | Action |", "|---|---|---|---|"]
    status_emoji = {"met": "✅", "gap": "❌", "risk": "⚠️", "unknown": "❓"}
    for item in compliance_items:
        emoji = status_emoji.get(item.get("status", "unknown"), "❓")
        rows.append(
            f"| {item.get('requirement', 'N/A')} "
            f"| {emoji} {item.get('status', 'unknown').upper()} "
            f"| {item.get('evidence', 'N/A')[:80]} "
            f"| {item.get('recommendation', 'N/A')[:80]} |"
        )
    return "\n".join(rows)


def _format_scoring_section(scoring_results: dict) -> str:
    if not scoring_results:
        return "_Scoring not available._"

    overall = scoring_results.get("overall_assessment", {})
    section_scores = scoring_results.get("section_scores", [])

    lines = [
        f"**Overall Fit Score:** {overall.get('overall_fit_score', 'N/A')}/100",
        f"**Funding Probability:** {overall.get('funding_probability', 'Unknown')}",
        f"**Competitive Position:** {overall.get('competitive_position', 'Unknown')}",
        "",
        "**Top Improvements Required:**",
    ]
    for improvement in overall.get("top_3_improvements", []):
        lines.append(f"{improvement.get('priority', '?')}. {improvement.get('action', '')} _(Impact: {improvement.get('impact', 'TBD')}, Effort: {improvement.get('effort', 'TBD')})_")

    if section_scores:
        lines.extend(["", "**Section Scores:**"])
        for s in section_scores:
            score_bar = "█" * (s.get("raw_score", 0) // 10) + "░" * (10 - s.get("raw_score", 0) // 10)
            lines.append(f"- {s.get('criterion', 'N/A')}: {s.get('raw_score', 0)}/100 [{score_bar}]")

    return "\n".join(lines)


def _assemble_full_report(
    llm_report: str,
    compliance_table: str,
    scoring_section: str,
    citations_md: str,
    reviewer_comments: str,
    metadata: dict,
) -> str:
    """Assemble the complete final report with all sections."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    header = f"_Generated by AI RFP Response Agent | {generated_at} | [LangSmith Traces Available]_\n\n---\n\n"

    # Inject structured sections into LLM report if not present
    report = llm_report

    # Append compliance table if not in LLM output
    if "| Requirement |" not in report and compliance_table != "_No compliance items checked._":
        report += f"\n\n## Compliance Scorecard\n\n{compliance_table}"

    # Append scoring section
    if scoring_section != "_Scoring not available._":
        report += f"\n\n## AI Proposal Readiness Score\n\n{scoring_section}"

    # Append reviewer comments if present
    if reviewer_comments:
        report += f"\n\n## Reviewer Notes\n\n> {reviewer_comments}"

    # Replace placeholder citations section
    if "## Citations" in report:
        parts = report.split("## Citations")
        report = parts[0] + "## Citations\n\n" + citations_md
    else:
        report += f"\n\n## Citations\n\n{citations_md}"

    return header + report


def _fallback_report(metadata: dict, compliance_items: list, outline: list) -> str:
    """Minimal fallback report if LLM generation fails."""
    title = metadata.get("title", "Unknown Opportunity")
    agency = metadata.get("issuing_agency", "Unknown Agency")
    deadline = metadata.get("deadline", "TBD")

    return f"""# RFP Response Brief: {title}

## Quick Reference
| Field | Value |
|---|---|
| Agency | {agency} |
| Deadline | {deadline} |
| Solicitation | {metadata.get("solicitation_number", "N/A")} |
| Award Type | {metadata.get("award_type", "N/A")} |

## Status
This report was generated with limited LLM output. Manual review required.

## Response Outline
{chr(10).join(f"- **{s.get('section_number', '?')}. {s.get('title', 'Section')}** ({s.get('page_allocation', '?')} pages)" for s in outline)}
"""


def _wrap_html(body: str, title: str) -> str:
    """Wrap HTML body in a styled document."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title} — RFP Response Brief</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                max-width: 1000px; margin: 40px auto; padding: 0 20px;
                color: #1a1a2e; background: #f8f9fa; }}
        h1 {{ color: #1e3a5f; border-bottom: 3px solid #4a90d9; padding-bottom: 12px; }}
        h2 {{ color: #2c5282; border-bottom: 1px solid #bee3f8; padding-bottom: 6px; margin-top: 32px; }}
        h3 {{ color: #2d3748; }}
        table {{ width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 0.9em; }}
        th {{ background: #2b6cb0; color: white; padding: 10px; text-align: left; }}
        td {{ padding: 8px 10px; border: 1px solid #e2e8f0; }}
        tr:nth-child(even) {{ background: #ebf8ff; }}
        blockquote {{ border-left: 4px solid #4a90d9; padding: 12px 16px; background: #ebf8ff;
                      margin: 16px 0; border-radius: 4px; }}
        code {{ background: #e2e8f0; padding: 2px 6px; border-radius: 3px; font-size: 0.9em; }}
        .status-go {{ color: #276749; font-weight: bold; }}
        .status-no-go {{ color: #c53030; font-weight: bold; }}
        .status-conditional {{ color: #b7791f; font-weight: bold; }}
        footer {{ margin-top: 48px; padding-top: 16px; border-top: 1px solid #e2e8f0;
                  color: #718096; font-size: 0.85em; text-align: center; }}
    </style>
</head>
<body>
{body}
<footer>
    <p>Generated by AI RFP Response Agent | Built with LangGraph, LangChain, LangSmith, Tavily, ChromaDB</p>
    <p>This document is AI-assisted. All claims should be verified by a qualified proposal professional before submission.</p>
</footer>
</body>
</html>"""
