"""
Drafting Agent — create structured response outline and win strategy.

Input:  rfp_metadata, rag_summary, agency_background, compliance_items
Output: response_outline, win_themes, differentiators, risks, draft_executive_summary
"""

import json
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

from graph.state import RFPState, ResponseSection
from prompts.drafting_prompt import (
    DRAFTING_SYSTEM_PROMPT,
    WIN_THEMES_PROMPT,
    OUTLINE_PROMPT,
    EXECUTIVE_SUMMARY_PROMPT,
)


def drafting_agent(state: RFPState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Generate response outline, win themes, and executive summary.

    This agent is the creative core of the workflow — it synthesizes all
    upstream research into a concrete proposal strategy.
    """
    print("[Drafting Agent] Building proposal strategy and outline...")

    metadata = state.get("rfp_metadata", {})
    rag_summary = state.get("rag_summary", "No internal content available.")
    agency_background = state.get("agency_background", "No agency research available.")
    org_name = state.get("org_name", "Our Organization")
    org_capabilities = state.get("org_capabilities_summary", "")
    compliance_items = state.get("compliance_items", [])

    # ── Step 1: Win themes ────────────────────────────────────────────────────
    win_themes_data = _generate_win_themes(
        llm, metadata, agency_background, org_capabilities, org_name
    )

    # ── Step 2: Response outline ──────────────────────────────────────────────
    outline = _generate_outline(
        llm, metadata, win_themes_data.get("win_themes", []), rag_summary
    )

    # ── Step 3: Executive summary ─────────────────────────────────────────────
    exec_summary = _generate_executive_summary(
        llm, metadata, win_themes_data.get("win_themes", []), org_name, org_capabilities
    )

    # Extract flat lists for state
    win_theme_list = [t.get("theme", "") for t in win_themes_data.get("win_themes", [])]
    differentiators = [t.get("differentiator", "") for t in win_themes_data.get("win_themes", []) if t.get("differentiator")]
    risks = win_themes_data.get("risks", [])

    print(f"[Drafting Agent] Generated {len(outline)} sections, {len(win_theme_list)} win themes.")

    return {
        "response_outline": outline,
        "win_themes": win_theme_list,
        "differentiators": differentiators,
        "risks": risks,
        "draft_executive_summary": exec_summary,
        "current_node": "drafting_agent",
    }


def _generate_win_themes(llm, metadata, agency_background, org_capabilities, org_name) -> dict:
    """Generate strategic win themes and risk register."""
    try:
        response = llm.invoke([
            SystemMessage(content=DRAFTING_SYSTEM_PROMPT),
            HumanMessage(content=WIN_THEMES_PROMPT.format(
                rfp_summary=f"{metadata.get('title', '')} | {metadata.get('issuing_agency', '')} | ${metadata.get('funding_amount_max', 'TBD')}",
                agency_background=agency_background[:1500],
                org_capabilities=org_capabilities or f"{org_name}: No capabilities provided.",
            )),
        ])
        content = response.content.strip()
        json_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
        if json_match:
            content = json_match.group(1)
        return json.loads(content)
    except Exception as e:
        print(f"[Drafting Agent] Win themes error: {e}")
        return {
            "win_themes": [
                {
                    "theme": "Proven track record of program delivery",
                    "tied_to_criterion": "Past Performance",
                    "supporting_evidence": "Prior grants successfully completed",
                    "differentiator": "Experienced team with relevant domain expertise",
                }
            ],
            "risks": [
                {"risk": "Competitive bidding environment", "mitigation": "Lead with outcomes and measurable impact"}
            ],
        }


def _generate_outline(llm, metadata, win_themes, rag_summary) -> list[ResponseSection]:
    """Generate section-by-section response outline."""
    evaluation_criteria = metadata.get("evaluation_criteria", [])
    page_limits = metadata.get("page_limits", {})

    criteria_str = json.dumps(evaluation_criteria, indent=2) if evaluation_criteria else "Not specified in RFP"
    limits_str = json.dumps(page_limits, indent=2) if page_limits else "Not specified"
    themes_str = "\n".join(f"- {t}" for t in win_themes[:5]) if win_themes else "- Demonstrate strong capabilities"

    try:
        response = llm.invoke([
            SystemMessage(content=DRAFTING_SYSTEM_PROMPT),
            HumanMessage(content=OUTLINE_PROMPT.format(
                metadata_json=json.dumps({k: v for k, v in metadata.items() if k != "raw_text_preview"}, indent=2),
                evaluation_criteria=criteria_str,
                page_limits=limits_str,
                win_themes=themes_str,
                rag_summary=rag_summary[:1000],
            )),
        ])
        content = response.content.strip()
        json_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
        if json_match:
            content = json_match.group(1)
        return json.loads(content)
    except Exception as e:
        print(f"[Drafting Agent] Outline error: {e}")
        return _default_outline(metadata)


def _generate_executive_summary(llm, metadata, win_themes, org_name, org_capabilities) -> str:
    """Generate a draft executive summary."""
    funding_min = metadata.get("funding_amount_min")
    funding_max = metadata.get("funding_amount_max")
    funding_str = (
        f"{funding_min:,.0f} - {funding_max:,.0f}" if funding_min and funding_max
        else str(funding_max or "TBD")
    )
    themes_str = "\n".join(f"- {t}" for t in win_themes[:3]) if win_themes else "- Strong organizational capability"

    try:
        response = llm.invoke([
            SystemMessage(content=DRAFTING_SYSTEM_PROMPT),
            HumanMessage(content=EXECUTIVE_SUMMARY_PROMPT.format(
                title=metadata.get("title", "Funding Opportunity"),
                issuing_agency=metadata.get("issuing_agency", "Agency"),
                funding_min=funding_min or 0,
                funding_max=funding_max or 0,
                deadline=metadata.get("deadline", "TBD"),
                win_themes=themes_str,
                org_name=org_name,
                org_capabilities=org_capabilities or f"{org_name} is an experienced organization.",
            )),
        ])
        return response.content.strip()
    except Exception as e:
        print(f"[Drafting Agent] Executive summary error: {e}")
        return f"[{org_name} — Draft Executive Summary to be written. Key themes: {', '.join(win_themes[:3])}]"


def _default_outline(metadata) -> list[ResponseSection]:
    """Fallback outline structure matching standard grant format."""
    return [
        {
            "section_number": "1",
            "title": "Executive Summary",
            "page_allocation": 2,
            "key_points": [
                "State the problem and our solution clearly",
                "Lead with strongest differentiator",
                "Name funding ask and timeline",
            ],
            "reused_content": [],
            "citations": [],
            "status": "draft",
        },
        {
            "section_number": "2",
            "title": "Statement of Need",
            "page_allocation": 3,
            "key_points": [
                "Document the problem with data",
                "Show community/organizational impact",
                "Tie to agency priorities",
            ],
            "reused_content": [],
            "citations": [],
            "status": "draft",
        },
        {
            "section_number": "3",
            "title": "Project Narrative / Technical Approach",
            "page_allocation": 6,
            "key_points": [
                "Describe methodology step-by-step",
                "Address each evaluation criterion",
                "Demonstrate innovation and feasibility",
            ],
            "reused_content": [],
            "citations": [],
            "status": "draft",
        },
        {
            "section_number": "4",
            "title": "Organizational Capability & Past Performance",
            "page_allocation": 2,
            "key_points": [
                "Name 3 directly relevant past projects",
                "Include award amounts and outcomes",
                "Highlight team qualifications",
            ],
            "reused_content": [],
            "citations": [],
            "status": "draft",
        },
        {
            "section_number": "5",
            "title": "Evaluation Plan & Metrics",
            "page_allocation": 1,
            "key_points": [
                "Define measurable outcomes",
                "Describe data collection methods",
                "Identify third-party evaluator if required",
            ],
            "reused_content": [],
            "citations": [],
            "status": "draft",
        },
        {
            "section_number": "6",
            "title": "Budget Narrative",
            "page_allocation": 2,
            "key_points": [
                "Justify each cost category",
                "Show cost-effectiveness",
                "Address matching/cost share if required",
            ],
            "reused_content": [],
            "citations": [],
            "status": "draft",
        },
    ]
