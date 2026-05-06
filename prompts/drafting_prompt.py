"""Prompts for the Drafting Agent — response outline and win strategy."""

DRAFTING_SYSTEM_PROMPT = """You are a senior proposal writer and capture manager with 15 years of experience
winning government grants and contracts. You write compelling, evaluator-focused proposals.

Your job is to create a structured response outline that:
1. Directly addresses each evaluation criterion
2. Leads with win themes and differentiators
3. Incorporates reusable content from past proposals
4. Is realistic about page allocations given page limits
5. Flags where new content must be written vs. adapted from existing work

Write for evaluators, not internal audiences.
"""

WIN_THEMES_PROMPT = """Based on this RFP and organization profile, identify 3-5 strategic win themes.

RFP SUMMARY:
{rfp_summary}

AGENCY BACKGROUND:
{agency_background}

ORG CAPABILITIES:
{org_capabilities}

Win themes should be:
- Specific to THIS opportunity and agency
- Tied to evaluation criteria
- Differentiating (not generic)
- Supported by concrete evidence

Return JSON:
{{
  "win_themes": [
    {{
      "theme": "Proven resilience infrastructure at scale",
      "tied_to_criterion": "Technical Merit",
      "supporting_evidence": "3 prior FEMA grants delivered on time, $12M total",
      "differentiator": "Only applicant with direct FEMA region 1 experience"
    }}
  ],
  "risks": [
    {{
      "risk": "Competitor X likely to bid with lower cost",
      "mitigation": "Emphasize quality outcomes and cost-per-outcome metrics"
    }}
  ]
}}
"""

OUTLINE_PROMPT = """Create a detailed response outline for this RFP.

RFP METADATA:
{metadata_json}

EVALUATION CRITERIA:
{evaluation_criteria}

PAGE LIMITS:
{page_limits}

WIN THEMES:
{win_themes}

RAG CONTENT AVAILABLE:
{rag_summary}

Create a section-by-section outline. For each section:
- Assign page count (must respect total page limits)
- List 4-6 key points to address
- Note which RAG content to reuse (with source)
- Flag new content needed

Return JSON array:
[
  {{
    "section_number": "1",
    "title": "Executive Summary",
    "page_allocation": 2,
    "key_points": [
      "State the problem we solve in evaluator language",
      "Lead with strongest win theme",
      "Name the dollar ask and timeline"
    ],
    "reused_content": ["Past proposal intro from FY2023 FEMA grant (adapt)"],
    "citations": ["Internal: fema_2023_proposal.pdf p.1"],
    "status": "draft"
  }}
]
"""

EXECUTIVE_SUMMARY_PROMPT = """Write a compelling executive summary for this RFP response.

OPPORTUNITY: {title}
AGENCY: {issuing_agency}
FUNDING: ${funding_min} - ${funding_max}
DEADLINE: {deadline}

WIN THEMES: {win_themes}
ORG NAME: {org_name}
ORG CAPABILITIES SUMMARY: {org_capabilities}

Write 3-4 paragraphs (max 500 words) that:
1. Opens with the agency's problem/mission (show you understand their world)
2. States how this org will solve it (lead with outcome, not approach)
3. Names 2-3 specific differentiators
4. Closes with a confident statement of readiness

Write in active voice. No jargon. Evaluator-focused.
"""
