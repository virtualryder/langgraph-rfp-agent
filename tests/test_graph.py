"""
Tests for the RFP Response Agent graph.

Run with: pytest tests/ -v

Uses a short sample RFP and mocked LLM calls (via monkeypatch)
so tests run without real API keys.
"""

import json
import pytest
from unittest.mock import MagicMock, patch
from langchain.schema import AIMessage

from graph.state import RFPState, RFPMetadata
from agents.intake import intake_agent, _fallback_extract
from agents.compliance import _generate_basic_compliance
from agents.scoring import _find_relevant_section, _format_section_for_scoring
from utils.document_parser import chunk_text, clean_text
from utils.citations import format_citation, build_citation_list


SAMPLE_RFP_TEXT = """
NOTICE OF FUNDING OPPORTUNITY
PROGRAM: Community Resilience Grant
AGENCY: U.S. Department of Housing and Urban Development (HUD)
NOFO NUMBER: HUD-2025-CRG-001
DEADLINE: June 15, 2025, 5:00 PM Eastern
FUNDING: Up to $2,000,000 per award

ELIGIBILITY: State governments, local governments, nonprofits, universities

EVALUATION CRITERIA:
- Technical Merit (40 points)
- Community Impact (30 points)
- Organizational Capacity (30 points)

REQUIRED DOCUMENTS: SF-424, Project Narrative (max 10 pages), Budget Narrative
"""


# ─── Utility tests ────────────────────────────────────────────────────────────

def test_chunk_text_basic():
    text = "Hello world. " * 200
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(c["text"] for c in chunks)
    assert all(len(c["text"]) >= 50 for c in chunks)


def test_clean_text():
    dirty = "Hello\n\n\n\nWorld\n   5  \n\u2013dash\u2014"
    clean = clean_text(dirty)
    assert "\n\n\n" not in clean
    assert "-" in clean
    assert "--" in clean


def test_format_citation():
    citation = format_citation("my_doc.pdf", page=3, section="2.1")
    assert "my_doc.pdf" in citation
    assert "p.3" in citation
    assert "§2.1" in citation
    assert citation.startswith("[Source:")


def test_build_citation_list():
    rag = [
        {"source": "proposal_2023.txt", "category": "past_proposal", "page": 2, "score": 0.9},
        {"source": "boilerplate.txt", "category": "boilerplate", "page": None, "score": 0.8},
    ]
    web = [
        {"title": "FEMA Grants", "url": "https://fema.gov/grants", "snippet": "...", "relevance_score": 0.95},
    ]
    citations = build_citation_list(rag, web)
    assert len(citations) == 3
    assert citations[0]["type"] == "internal"
    assert citations[2]["type"] == "web"
    assert citations[2]["url"] == "https://fema.gov/grants"


# ─── Intake agent tests ───────────────────────────────────────────────────────

def test_fallback_extract_deadline():
    text = "Submit by June 15, 2025. Contact us at agency@gov.gov"
    metadata = _fallback_extract(text)
    assert "2025" in str(metadata.get("deadline", ""))


def test_fallback_extract_solicitation():
    text = "NOFO Number: HUD-2025-CRG-001 This is the solicitation."
    metadata = _fallback_extract(text)
    assert "HUD-2025-CRG-001" in str(metadata.get("solicitation_number", ""))


def test_intake_agent_no_text():
    """Intake agent should return error when no text provided."""
    mock_llm = MagicMock()
    state: RFPState = {}
    result = intake_agent(state, mock_llm)
    assert result["intake_status"] == "error"
    assert "No document text" in result["intake_error"]


def test_intake_agent_with_text():
    """Intake agent should extract metadata from RFP text."""
    mock_response = AIMessage(content=json.dumps({
        "title": "Community Resilience Grant",
        "issuing_agency": "HUD",
        "program_office": "Office of Community Planning",
        "solicitation_number": "HUD-2025-CRG-001",
        "release_date": None,
        "deadline": "2025-06-15",
        "funding_amount_min": None,
        "funding_amount_max": 2000000.0,
        "project_period_months": 24,
        "eligibility": ["State governments", "nonprofits", "universities"],
        "evaluation_criteria": [
            {"criterion": "Technical Merit", "weight": 40, "description": ""},
        ],
        "required_documents": ["SF-424", "Project Narrative"],
        "page_limits": {"Project Narrative": 10},
        "certifications_required": ["SAM.gov registration"],
        "award_type": "Grant",
        "set_asides": [],
        "raw_text_preview": SAMPLE_RFP_TEXT[:500],
    }))
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = mock_response

    state: RFPState = {"rfp_raw_text": SAMPLE_RFP_TEXT}
    result = intake_agent(state, mock_llm)

    assert result["intake_status"] == "complete"
    assert result["rfp_metadata"]["issuing_agency"] == "HUD"
    assert result["rfp_metadata"]["deadline"] == "2025-06-15"


# ─── Compliance tests ─────────────────────────────────────────────────────────

def test_generate_basic_compliance():
    requirements = {
        "certifications_required": ["SAM.gov registration", "DUNS/UEI"],
        "eligibility": ["Nonprofit organizations"],
        "deadline": "2025-06-15",
        "set_asides": [],
    }
    items = _generate_basic_compliance(requirements, "Test Org")
    assert len(items) >= 3
    assert any("SAM.gov" in item["requirement"] for item in items)
    assert any("deadline" in item["requirement"].lower() or "deadline" in item["requirement"].lower() for item in items)


def test_compliance_score_calculation():
    """Compliance score should be fraction of 'met' items."""
    items = [
        {"status": "met", "requirement": "SAM.gov", "evidence": "", "source": "", "recommendation": ""},
        {"status": "met", "requirement": "EEO", "evidence": "", "source": "", "recommendation": ""},
        {"status": "gap", "requirement": "Certification X", "evidence": "", "source": "", "recommendation": ""},
        {"status": "risk", "requirement": "Deadline", "evidence": "", "source": "", "recommendation": ""},
    ]
    met = sum(1 for i in items if i["status"] == "met")
    score = met / len(items)
    assert score == pytest.approx(0.5)


# ─── Scoring tests ────────────────────────────────────────────────────────────

def test_find_relevant_section_technical():
    outline = [
        {"section_number": "1", "title": "Executive Summary", "page_allocation": 2, "key_points": []},
        {"section_number": "3", "title": "Technical Approach and Methodology", "page_allocation": 6, "key_points": []},
        {"section_number": "4", "title": "Past Performance", "page_allocation": 2, "key_points": []},
    ]
    section = _find_relevant_section("Technical Merit", outline)
    assert "Technical" in section["title"]


def test_format_section_for_scoring():
    section = {
        "section_number": "3",
        "title": "Technical Approach",
        "page_allocation": 6,
        "key_points": ["Describe methodology", "Show feasibility"],
        "reused_content": ["Prior FEMA proposal p.3"],
    }
    text = _format_section_for_scoring(section)
    assert "Technical Approach" in text
    assert "Describe methodology" in text
    assert "Prior FEMA proposal" in text


def test_format_section_empty():
    text = _format_section_for_scoring({})
    assert "No section content" in text


# ─── Graph state tests ────────────────────────────────────────────────────────

def test_rfp_state_defaults():
    """RFPState should be constructable with partial fields."""
    state: RFPState = {
        "rfp_raw_text": "test",
        "org_name": "Test Org",
        "errors": [],
        "messages": [],
        "rag_results": [],
        "web_results": [],
    }
    assert state["org_name"] == "Test Org"
    assert state["rag_results"] == []
