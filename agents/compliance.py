"""
Compliance Agent — check must-have requirements against org capabilities.

Input:  rfp_metadata, rag_results, org_name, org_capabilities_summary
Output: compliance_items, compliance_score, go_no_go_recommendation, compliance_summary
"""

import json
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

from graph.state import RFPState, ComplianceItem
from prompts.compliance_prompt import (
    COMPLIANCE_SYSTEM_PROMPT,
    COMPLIANCE_CHECK_PROMPT,
    GO_NO_GO_PROMPT,
)


def compliance_agent(state: RFPState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Check compliance with RFP requirements.

    Evaluates:
      - Eligibility criteria (entity type, geography, size)
      - Required certifications (SAM.gov, DUNS/UEI, others)
      - Deadlines and feasibility
      - Page and format requirements
      - Set-aside restrictions (if any)

    Returns compliance scorecard and go/no-go recommendation.
    """
    print("[Compliance Agent] Checking requirements...")

    metadata = state.get("rfp_metadata", {})
    org_name = state.get("org_name", "Our Organization")
    org_capabilities = state.get("org_capabilities_summary", "")

    # Augment org capabilities with RAG content
    rag_results = state.get("rag_results", [])
    capability_docs = [
        r["content"] for r in rag_results if r.get("category") == "capability"
    ]
    if capability_docs:
        org_capabilities += "\n\n--- FROM KNOWLEDGE BASE ---\n" + "\n".join(capability_docs[:3])

    # Build requirements summary for compliance check
    requirements = {
        "eligibility": metadata.get("eligibility", []),
        "certifications_required": metadata.get("certifications_required", []),
        "award_type": metadata.get("award_type", "Unknown"),
        "set_asides": metadata.get("set_asides", []),
        "deadline": metadata.get("deadline"),
        "page_limits": metadata.get("page_limits", {}),
        "required_documents": metadata.get("required_documents", []),
    }

    # ── Run compliance check ──────────────────────────────────────────────────
    try:
        response = llm.invoke([
            SystemMessage(content=COMPLIANCE_SYSTEM_PROMPT),
            HumanMessage(content=COMPLIANCE_CHECK_PROMPT.format(
                requirements_json=json.dumps(requirements, indent=2),
                org_capabilities=org_capabilities or f"{org_name}: No capability statement provided.",
            )),
        ])

        content = response.content.strip()
        json_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
        if json_match:
            content = json_match.group(1)

        compliance_items: list[ComplianceItem] = json.loads(content)

    except Exception as e:
        print(f"[Compliance Agent] LLM error: {e}")
        # Fallback: generate basic items from metadata
        compliance_items = _generate_basic_compliance(requirements, org_name)

    # ── Calculate compliance score ────────────────────────────────────────────
    if compliance_items:
        met_count = sum(1 for item in compliance_items if item.get("status") == "met")
        gap_count = sum(1 for item in compliance_items if item.get("status") == "gap")
        risk_count = sum(1 for item in compliance_items if item.get("status") == "risk")
        total = len(compliance_items)
        score = met_count / total if total > 0 else 0.0
    else:
        met_count = gap_count = risk_count = 0
        score = 0.5

    # ── Go/No-Go recommendation ───────────────────────────────────────────────
    try:
        go_response = llm.invoke([
            SystemMessage(content=COMPLIANCE_SYSTEM_PROMPT),
            HumanMessage(content=GO_NO_GO_PROMPT.format(
                compliance_items_json=json.dumps(compliance_items, indent=2),
                org_name=org_name,
                opportunity_title=metadata.get("title", "Unknown"),
                deadline=metadata.get("deadline", "Unknown"),
            )),
        ])
        go_content = go_response.content.strip()
        json_match2 = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", go_content)
        if json_match2:
            go_content = json_match2.group(1)

        go_data = json.loads(go_content)
        recommendation = go_data.get("recommendation", "conditional-go")
        rationale = go_data.get("rationale", "")
        conditions = go_data.get("conditions", [])

    except Exception as e:
        print(f"[Compliance Agent] Go/No-Go LLM error: {e}")
        if gap_count > 2:
            recommendation = "no-go"
            rationale = f"Found {gap_count} compliance gaps that may disqualify this application."
            conditions = []
        elif gap_count > 0 or risk_count > 1:
            recommendation = "conditional-go"
            rationale = f"Generally compliant with {risk_count} risks and {gap_count} gaps to resolve."
            conditions = [item["requirement"] for item in compliance_items if item.get("status") in ("gap", "risk")][:3]
        else:
            recommendation = "go"
            rationale = f"All {met_count} checked requirements appear to be met."
            conditions = []

    # Build summary
    summary_lines = [
        f"Compliance Score: {score:.0%} ({met_count} met, {risk_count} at risk, {gap_count} gaps)",
        f"Recommendation: {recommendation.upper()}",
    ]
    if conditions:
        summary_lines.append(f"Conditions: {'; '.join(conditions)}")
    if rationale:
        summary_lines.append(f"Rationale: {rationale}")

    compliance_summary = "\n".join(summary_lines)

    print(f"[Compliance Agent] Score: {score:.0%} | Recommendation: {recommendation}")

    return {
        "compliance_items": compliance_items,
        "compliance_score": score,
        "go_no_go_recommendation": recommendation,
        "compliance_summary": compliance_summary,
        "current_node": "compliance_agent",
    }


def _generate_basic_compliance(requirements: dict, org_name: str) -> list[ComplianceItem]:
    """Fallback: generate basic compliance checklist from raw requirements."""
    items: list[ComplianceItem] = []

    for cert in requirements.get("certifications_required", []):
        items.append({
            "requirement": cert,
            "status": "unknown",
            "evidence": "No capability statement provided",
            "source": "no evidence found",
            "recommendation": f"Verify {cert} status before submission",
        })

    for elig in requirements.get("eligibility", []):
        items.append({
            "requirement": f"Eligible entity type: {elig}",
            "status": "unknown",
            "evidence": f"Need to confirm {org_name} qualifies as: {elig}",
            "source": "no evidence found",
            "recommendation": f"Confirm organization type matches: {elig}",
        })

    if requirements.get("deadline"):
        items.append({
            "requirement": f"Deadline: {requirements['deadline']}",
            "status": "risk",
            "evidence": "Deadline identified — confirm adequate lead time",
            "source": "RFP document",
            "recommendation": "Build backwards schedule from deadline immediately",
        })

    if requirements.get("set_asides"):
        for sa in requirements["set_asides"]:
            items.append({
                "requirement": f"Set-aside: {sa}",
                "status": "unknown",
                "evidence": f"Must verify {org_name} holds {sa} certification",
                "source": "RFP document",
                "recommendation": f"Confirm {sa} certification or find teaming partner",
            })

    return items or [{
        "requirement": "General eligibility",
        "status": "unknown",
        "evidence": "Manual review required",
        "source": "RFP document",
        "recommendation": "Review all eligibility requirements in full RFP text",
    }]
