"""
Intake Agent — parse uploaded RFP/NOFO and extract structured metadata.

Input:  rfp_file_path or rfp_raw_text
Output: rfp_metadata (RFPMetadata TypedDict), intake_status
"""

import json
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

from graph.state import RFPState, RFPMetadata
from prompts.intake_prompt import (
    INTAKE_SYSTEM_PROMPT,
    INTAKE_EXTRACTION_PROMPT,
    INTAKE_SUMMARY_PROMPT,
)
from utils.document_parser import extract_text_from_file, clean_text, truncate_for_llm


def intake_agent(state: RFPState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Parse RFP document and extract structured metadata.

    Handles both file-path and raw-text inputs.
    Uses GPT-4o with structured JSON output.
    """
    print("[Intake Agent] Starting document parsing...")

    # ── 1. Get raw text ───────────────────────────────────────────────────────
    raw_text = state.get("rfp_raw_text", "")

    if not raw_text and state.get("rfp_file_path"):
        try:
            raw_text = extract_text_from_file(state["rfp_file_path"])
            raw_text = clean_text(raw_text)
        except Exception as e:
            return {
                "intake_status": "error",
                "intake_error": f"Failed to parse document: {e}",
                "current_node": "intake_agent",
                "errors": [f"Intake error: {e}"],
            }

    if not raw_text:
        return {
            "intake_status": "error",
            "intake_error": "No document text provided",
            "current_node": "intake_agent",
            "errors": ["No RFP text available for intake"],
        }

    # Store cleaned text in state
    truncated = truncate_for_llm(raw_text, max_chars=14000)

    # ── 2. Extract structured metadata ───────────────────────────────────────
    prompt = INTAKE_EXTRACTION_PROMPT.format(rfp_text=truncated)

    try:
        response = llm.invoke([
            SystemMessage(content=INTAKE_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])
        content = response.content.strip()

        # Extract JSON from response (handle markdown code blocks)
        json_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
        if json_match:
            content = json_match.group(1)

        metadata: RFPMetadata = json.loads(content)

    except json.JSONDecodeError as e:
        # Partial extraction fallback
        metadata = _fallback_extract(raw_text)
        print(f"[Intake Agent] JSON parse error, using fallback: {e}")

    except Exception as e:
        return {
            "intake_status": "error",
            "intake_error": f"LLM extraction failed: {e}",
            "current_node": "intake_agent",
            "errors": [f"Intake LLM error: {e}"],
        }

    # Add raw text preview
    metadata["raw_text_preview"] = raw_text[:500]

    print(f"[Intake Agent] Extracted: {metadata.get('title', 'Unknown title')}")
    print(f"[Intake Agent] Deadline: {metadata.get('deadline', 'Not found')}")
    print(f"[Intake Agent] Agency: {metadata.get('issuing_agency', 'Unknown')}")

    return {
        "rfp_raw_text": raw_text,
        "rfp_metadata": metadata,
        "intake_status": "complete",
        "current_node": "intake_agent",
    }


def _fallback_extract(text: str) -> RFPMetadata:
    """
    Regex-based fallback extraction when LLM JSON parsing fails.
    Extracts common patterns from government RFPs.
    """
    metadata: RFPMetadata = {
        "title": "",
        "issuing_agency": "",
        "program_office": "",
        "solicitation_number": "",
        "release_date": None,
        "deadline": None,
        "funding_amount_min": None,
        "funding_amount_max": None,
        "project_period_months": None,
        "eligibility": [],
        "evaluation_criteria": [],
        "required_documents": [],
        "page_limits": {},
        "certifications_required": [],
        "award_type": "Grant",
        "set_asides": [],
        "raw_text_preview": text[:500],
    }

    # Deadline patterns
    deadline_match = re.search(
        r"(?:deadline|due date|submit by|close[sd]? on)[:\s]+([A-Z][a-z]+ \d{1,2},? \d{4}|\d{4}-\d{2}-\d{2})",
        text, re.IGNORECASE
    )
    if deadline_match:
        metadata["deadline"] = deadline_match.group(1)

    # Solicitation number
    sol_match = re.search(
        r"(?:solicitation|NOFO|FOA|RFP|CFDA)[#\s:]+([A-Z0-9\-]+)",
        text, re.IGNORECASE
    )
    if sol_match:
        metadata["solicitation_number"] = sol_match.group(1)

    # Dollar amounts
    amounts = re.findall(r"\$[\d,]+(?:\.\d+)?(?:\s*million)?", text[:3000])
    if amounts:
        metadata["funding_amount_max"] = float(
            amounts[0].replace("$", "").replace(",", "").replace(" million", "e6")
        )

    return metadata
