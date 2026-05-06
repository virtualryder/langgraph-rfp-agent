"""
Scoring Agent — evaluate proposal fit and readiness before human review.

This agent acts as a "pre-reviewer" — simulating the evaluator's perspective
to surface weaknesses BEFORE the human approval gate.

Input:  rfp_metadata, compliance_items, response_outline, win_themes, rag_results
Output: scoring_results (section scores, overall fit score, reviewer concerns, recommendations)

Why this matters for FDE/AI Architect roles:
  - Shows you understand evaluation methodology, not just LLM generation
  - Demonstrates structured reasoning with rubric-based scoring
  - Gives proposal teams actionable feedback before submission
  - Separates this from a "chat with PDFs" demo
"""

import json
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

from graph.state import RFPState


SCORING_SYSTEM_PROMPT = """You are a senior grant reviewer with 20 years of experience evaluating
government grants, federal contracts, and research proposals.

You think like an evaluator: you score proposals against specific criteria,
flag weaknesses, and identify gaps that lead to deductions.

Your job is to pre-score a proposal BEFORE submission to identify:
1. What will impress evaluators (strengths to amplify)
2. What will concern evaluators (weaknesses to fix)
3. What is missing entirely (fatal gaps)
4. Overall probability of success given competition
"""

SECTION_SCORING_PROMPT = """Score this draft proposal section for the evaluation criterion.

EVALUATION CRITERION: {criterion}
CRITERION WEIGHT: {weight}%
DESCRIPTION: {description}

DRAFT SECTION CONTENT:
{section_content}

EVALUATOR PERSPECTIVE:
Score this section 1-100 and explain like a federal grant reviewer.

Return JSON:
{{
  "criterion": "{criterion}",
  "raw_score": 75,
  "weighted_score": 22.5,
  "strengths": ["Specific strength 1", "Specific strength 2"],
  "weaknesses": ["Specific weakness 1", "Specific weakness 2"],
  "fatal_gaps": ["Any fatal gap or required element missing"],
  "reviewer_notes": "What a real reviewer would write in their evaluation",
  "recommendations": ["Specific fix 1", "Specific fix 2"]
}}
"""

OVERALL_SCORING_PROMPT = """Provide an overall proposal readiness assessment.

OPPORTUNITY: {title}
AGENCY: {agency}
FUNDING: ${funding}

COMPLIANCE: {compliance_score:.0%} compliant | {go_no_go}
SECTION SCORES:
{section_scores_summary}

WIN THEMES:
{win_themes}

KNOWN INTERNAL CONTENT: {rag_summary}

Assess overall:
1. Probability of funding (given typical competition)
2. Most critical improvements needed (top 3)
3. Competitive position estimate
4. Missing information that blocks strong submission

Return JSON:
{{
  "overall_fit_score": 0-100,
  "funding_probability": "Low|Medium|High|Very High",
  "funding_probability_rationale": "...",
  "top_3_improvements": [
    {{"priority": 1, "action": "...", "impact": "...", "effort": "Low|Medium|High"}}
  ],
  "competitive_position": "Strong|Moderate|Weak|Unknown",
  "blocking_gaps": ["Gap 1", "Gap 2"],
  "ready_to_submit": false,
  "readiness_rationale": "...",
  "suggested_teaming": "If specific expertise is missing, suggest teaming partners"
}}
"""


def scoring_agent(state: RFPState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Pre-score the proposal against RFP evaluation criteria.

    Runs BEFORE the human review gate so reviewers see the AI's critique
    alongside the draft — enabling higher-quality human feedback.
    """
    print("[Scoring Agent] Evaluating proposal readiness...")

    metadata = state.get("rfp_metadata", {})
    compliance_items = state.get("compliance_items", [])
    response_outline = state.get("response_outline", [])
    win_themes = state.get("win_themes", [])
    rag_summary = state.get("rag_summary", "")
    compliance_score = state.get("compliance_score", 0.5)
    go_no_go = state.get("go_no_go_recommendation", "unknown")

    evaluation_criteria = metadata.get("evaluation_criteria", [])

    # ── Score each section against its evaluation criterion ───────────────────
    section_scores = []

    if evaluation_criteria and response_outline:
        for criterion_data in evaluation_criteria[:5]:  # Cap at 5 to manage cost
            criterion = criterion_data.get("criterion", "Unknown")
            weight = criterion_data.get("weight", 20)
            description = criterion_data.get("description", "")

            # Find the most relevant outline section
            relevant_section = _find_relevant_section(criterion, response_outline)
            section_content = _format_section_for_scoring(relevant_section)

            try:
                response = llm.invoke([
                    SystemMessage(content=SCORING_SYSTEM_PROMPT),
                    HumanMessage(content=SECTION_SCORING_PROMPT.format(
                        criterion=criterion,
                        weight=weight,
                        description=description,
                        section_content=section_content,
                    )),
                ])
                content = response.content.strip()
                json_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
                if json_match:
                    content = json_match.group(1)
                score_data = json.loads(content)
                section_scores.append(score_data)

            except Exception as e:
                print(f"[Scoring Agent] Section score error for {criterion}: {e}")
                section_scores.append({
                    "criterion": criterion,
                    "raw_score": 65,
                    "weighted_score": weight * 0.65,
                    "strengths": ["Outline exists"],
                    "weaknesses": ["Insufficient detail in current outline"],
                    "fatal_gaps": [],
                    "reviewer_notes": "Insufficient content to evaluate fully.",
                    "recommendations": [f"Expand {criterion} section with specific examples"],
                })

    else:
        # No criteria or outline — generic scoring
        section_scores = [{
            "criterion": "Overall Proposal Quality",
            "raw_score": 60,
            "weighted_score": 60.0,
            "strengths": ["Structured approach identified"],
            "weaknesses": ["Evaluation criteria not extracted from RFP"],
            "fatal_gaps": ["Need full RFP text to score against criteria"],
            "reviewer_notes": "Could not score against specific criteria.",
            "recommendations": ["Ensure full RFP is uploaded with evaluation rubric"],
        }]

    # ── Overall assessment ────────────────────────────────────────────────────
    scores_summary = "\n".join(
        f"- {s['criterion']}: {s['raw_score']}/100 (weighted: {s.get('weighted_score', 'N/A')})"
        for s in section_scores
    )

    themes_str = "\n".join(f"- {t}" for t in win_themes[:5]) or "- Not yet defined"

    try:
        overall_response = llm.invoke([
            SystemMessage(content=SCORING_SYSTEM_PROMPT),
            HumanMessage(content=OVERALL_SCORING_PROMPT.format(
                title=metadata.get("title", "Unknown"),
                agency=metadata.get("issuing_agency", "Unknown"),
                funding=metadata.get("funding_amount_max", "TBD"),
                compliance_score=compliance_score,
                go_no_go=go_no_go,
                section_scores_summary=scores_summary,
                win_themes=themes_str,
                rag_summary=rag_summary[:500],
            )),
        ])
        overall_content = overall_response.content.strip()
        json_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", overall_content)
        if json_match:
            overall_content = json_match.group(1)
        overall_assessment = json.loads(overall_content)

    except Exception as e:
        print(f"[Scoring Agent] Overall assessment error: {e}")
        avg_score = sum(s.get("raw_score", 60) for s in section_scores) / max(len(section_scores), 1)
        overall_assessment = {
            "overall_fit_score": int(avg_score),
            "funding_probability": "Medium" if avg_score >= 65 else "Low",
            "funding_probability_rationale": f"Based on section scoring average of {avg_score:.0f}/100",
            "top_3_improvements": [
                {"priority": 1, "action": "Expand technical approach with specific methodology", "impact": "High", "effort": "Medium"},
                {"priority": 2, "action": "Add quantified past performance examples", "impact": "High", "effort": "Low"},
                {"priority": 3, "action": "Strengthen alignment with agency priorities", "impact": "Medium", "effort": "Low"},
            ],
            "competitive_position": "Moderate",
            "blocking_gaps": [],
            "ready_to_submit": False,
            "readiness_rationale": "Draft outline ready but needs content development",
            "suggested_teaming": "None identified",
        }

    print(f"[Scoring Agent] Overall fit: {overall_assessment.get('overall_fit_score', 0)}/100 | "
          f"Probability: {overall_assessment.get('funding_probability', 'Unknown')}")

    return {
        "scoring_results": {
            "section_scores": section_scores,
            "overall_assessment": overall_assessment,
        },
        "current_node": "scoring_agent",
    }


def _find_relevant_section(criterion: str, outline: list[dict]) -> dict:
    """Find the most relevant outline section for a given criterion."""
    criterion_lower = criterion.lower()
    keyword_map = {
        "technical": ["technical", "approach", "methodology", "project narrative"],
        "past performance": ["past performance", "capability", "experience"],
        "management": ["management", "team", "organizational"],
        "evaluation": ["evaluation", "metrics", "outcomes", "measurement"],
        "budget": ["budget", "cost", "financial"],
    }

    best_match = None
    best_score = 0

    for section in outline:
        title_lower = section.get("title", "").lower()
        match_score = 0

        # Direct keyword match
        for key, keywords in keyword_map.items():
            if key in criterion_lower:
                if any(kw in title_lower for kw in keywords):
                    match_score = 2

        # Partial title overlap
        criterion_words = set(criterion_lower.split())
        title_words = set(title_lower.split())
        overlap = len(criterion_words & title_words)
        match_score += overlap

        if match_score > best_score:
            best_score = match_score
            best_match = section

    return best_match or (outline[0] if outline else {})


def _format_section_for_scoring(section: dict) -> str:
    """Format an outline section as text for the scoring prompt."""
    if not section:
        return "No section content available."

    lines = [
        f"Section {section.get('section_number', '?')}: {section.get('title', 'Unknown')}",
        f"Page allocation: {section.get('page_allocation', 'Unknown')} pages",
        "",
        "Key Points:",
    ]
    for point in section.get("key_points", []):
        lines.append(f"  - {point}")

    if section.get("reused_content"):
        lines.append("\nReused Content Sources:")
        for rc in section.get("reused_content", []):
            lines.append(f"  - {rc}")

    return "\n".join(lines)
