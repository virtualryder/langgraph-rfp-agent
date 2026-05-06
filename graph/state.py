"""
RFP Response Agent — LangGraph State Definition

This TypedDict is the single source of truth flowing through every node.
LangGraph checkpoints this state at each node boundary, enabling:
  - Human-in-the-loop interrupts (reviewer_node)
  - Resume after approval
  - Full auditability via LangSmith
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, TypedDict
import operator


# ─── Sub-schemas ─────────────────────────────────────────────────────────────

class RFPMetadata(TypedDict, total=False):
    """Structured output from intake_agent."""
    title: str                          # "FY2025 Community Resilience NOFO"
    issuing_agency: str                 # "FEMA / DHS"
    program_office: str                 # "FEMA Grants Program Directorate"
    solicitation_number: str            # "DHS-25-MT-047-00-01"
    release_date: Optional[str]         # ISO date string
    deadline: Optional[str]             # ISO date string — CRITICAL
    funding_amount_min: Optional[float]
    funding_amount_max: Optional[float]
    project_period_months: Optional[int]
    eligibility: list[str]              # ["State govts", "Tribal nations", ...]
    evaluation_criteria: list[dict]     # [{"criterion": "Technical Merit", "weight": 30}, ...]
    required_documents: list[str]       # ["SF-424", "Project Narrative", ...]
    page_limits: dict[str, int]         # {"Project Narrative": 15, "Budget Narrative": 5}
    certifications_required: list[str]  # ["SAM.gov registration", "DUNS/UEI", ...]
    award_type: str                     # "Cooperative Agreement" | "Grant" | "Contract"
    set_asides: list[str]              # ["SDVOSB", "8(a)", "HUBZone", ...]
    raw_text_preview: str               # First 2000 chars for quick reference


class ComplianceItem(TypedDict):
    """A single compliance check result."""
    requirement: str        # "Must be SAM.gov registered"
    status: Literal["met", "gap", "unknown", "risk"]
    evidence: str           # "Org is SAM.gov registered (exp. 2026-03)"
    source: str             # "Org capability doc, p.2"
    recommendation: str     # "Confirm registration renewal before deadline"


class RAGResult(TypedDict):
    """A retrieved knowledge base chunk with citation."""
    content: str
    source: str             # filename or doc title
    page: Optional[int]
    score: float            # cosine similarity
    category: str           # "past_proposal" | "boilerplate" | "pricing" | "capability"


class WebResearchResult(TypedDict):
    """A Tavily search result."""
    query: str
    title: str
    url: str
    snippet: str
    relevance_score: float


class ResponseSection(TypedDict):
    """One section of the draft response outline."""
    section_number: str     # "1.1"
    title: str              # "Executive Summary"
    page_allocation: int    # suggested page count
    key_points: list[str]   # bullet points to address
    reused_content: list[str]  # excerpts from RAG knowledge base
    citations: list[str]    # source references
    status: Literal["draft", "approved", "needs_revision"]


# ─── Main State ───────────────────────────────────────────────────────────────

class RFPState(TypedDict, total=False):
    """
    Central state object for the RFP Response Agent graph.

    Fields marked with Annotated[list, operator.add] support parallel node
    writes (LangGraph merges them automatically).
    """

    # ── Inputs ────────────────────────────────────────────────────────────────
    rfp_file_path: str              # Uploaded file path
    rfp_raw_text: str               # Full extracted text
    org_name: str                   # Submitting org name
    org_capabilities_summary: str   # Brief org description for context
    user_notes: str                 # Any analyst notes entered in UI

    # ── Intake Agent outputs ──────────────────────────────────────────────────
    rfp_metadata: RFPMetadata
    intake_status: Literal["pending", "complete", "error"]
    intake_error: Optional[str]

    # ── RAG Agent outputs ─────────────────────────────────────────────────────
    rag_results: Annotated[list[RAGResult], operator.add]
    rag_summary: str                # Synthesized summary of retrieved content

    # ── Web Research Agent outputs ────────────────────────────────────────────
    web_results: Annotated[list[WebResearchResult], operator.add]
    agency_background: str          # Synthesized agency/program background
    recent_awards: list[dict]       # Recent awards from this agency/program

    # ── Compliance Agent outputs ──────────────────────────────────────────────
    compliance_items: list[ComplianceItem]
    compliance_score: float         # 0.0–1.0 (fraction of "met" items)
    go_no_go_recommendation: Literal["go", "no-go", "conditional-go"]
    compliance_summary: str

    # ── Drafting Agent outputs ────────────────────────────────────────────────
    response_outline: list[ResponseSection]
    win_themes: list[str]           # 3-5 strategic win themes
    differentiators: list[str]      # Why this org should win
    risks: list[dict]               # [{"risk": "...", "mitigation": "..."}]
    draft_executive_summary: str

    # ── Human Review ──────────────────────────────────────────────────────────
    review_status: Literal["pending", "approved", "revision_requested"]
    reviewer_comments: Optional[str]
    revision_instructions: Optional[str]

    # ── Output Agent ──────────────────────────────────────────────────────────
    final_report_md: str            # Formatted Markdown report
    final_report_html: str          # HTML version for display
    all_citations: list[dict]       # Unified citation list

    # ── Graph control ─────────────────────────────────────────────────────────
    current_node: str               # For UI progress tracking
    errors: Annotated[list[str], operator.add]
    messages: Annotated[list[Any], operator.add]  # LangChain message history
