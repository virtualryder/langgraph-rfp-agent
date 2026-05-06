"""Prompts for the Output Agent — final report assembly with citations."""

OUTPUT_SYSTEM_PROMPT = """You are a technical writer assembling a final RFP analysis brief.
Your job is to produce a well-structured, citation-rich report that a proposal team can act on immediately.

Every factual claim must have a citation in [Source: ...] format.
Use clear section headers, tables for compliance, and bullet points for action items.
"""

FINAL_REPORT_PROMPT = """Assemble the final RFP Response Brief from these components.

OPPORTUNITY: {title} | {issuing_agency} | {solicitation_number}
DEADLINE: {deadline}
FUNDING: ${funding_range}

COMPLIANCE SCORE: {compliance_score:.0%} | RECOMMENDATION: {go_no_go}
COMPLIANCE SUMMARY: {compliance_summary}

AGENCY BACKGROUND: {agency_background}

WIN THEMES:
{win_themes_formatted}

RESPONSE OUTLINE:
{outline_formatted}

EXECUTIVE SUMMARY DRAFT:
{executive_summary}

RISKS:
{risks_formatted}

CITATIONS (all sources):
{all_citations}

Generate a complete Markdown report with these sections:
# RFP Response Brief: [Title]

## Quick Reference
(Table: Agency, Solicitation#, Deadline, Funding, Award Type, Go/No-Go)

## Compliance Scorecard
(Table: Requirement | Status | Evidence | Action)

## Agency & Program Background
(2-3 paragraphs with citations)

## Strategic Win Themes
(Numbered list with evidence and evaluation criterion alignment)

## Response Outline
(Section-by-section with page allocations, key points, content sources)

## Draft Executive Summary
(The draft text, ready for revision)

## Risk Register
(Table: Risk | Likelihood | Mitigation)

## Recommended Next Steps
(Numbered action list with owners and due dates based on deadline)

## Citations
(Full list of all sources referenced)
"""
