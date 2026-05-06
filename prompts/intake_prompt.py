"""Prompts for the Intake Agent — structured extraction from RFP text."""

INTAKE_SYSTEM_PROMPT = """You are an expert grants analyst and government contracting specialist.
Your job is to extract structured metadata from RFPs, NOFOs, and government solicitations.

Extract every field you can find. If a field is not present in the document, use null.
Be precise with dates (ISO format: YYYY-MM-DD), dollar amounts (numeric, no symbols), and lists.

For evaluation_criteria, extract each criterion with its name and point weight (if stated).
For required_documents, list every attachment, form, and submission component mentioned.
For eligibility, list every eligible entity type mentioned.
"""

INTAKE_EXTRACTION_PROMPT = """Extract structured metadata from this RFP/NOFO document text.

DOCUMENT TEXT:
{rfp_text}

Return a JSON object with these exact fields:
{{
  "title": "Full title of the solicitation",
  "issuing_agency": "Agency name",
  "program_office": "Program office or division",
  "solicitation_number": "Solicitation/FOA/NOFO number",
  "release_date": "YYYY-MM-DD or null",
  "deadline": "YYYY-MM-DD or null",
  "funding_amount_min": 0.0 or null,
  "funding_amount_max": 0.0 or null,
  "project_period_months": 0 or null,
  "eligibility": ["list", "of", "eligible", "entity", "types"],
  "evaluation_criteria": [
    {{"criterion": "Technical Merit", "weight": 40, "description": "..."}},
    {{"criterion": "Past Performance", "weight": 30, "description": "..."}}
  ],
  "required_documents": ["SF-424", "Project Narrative", "Budget", "..."],
  "page_limits": {{"Project Narrative": 15, "Budget Narrative": 5}},
  "certifications_required": ["SAM.gov registration", "..."],
  "award_type": "Grant | Cooperative Agreement | Contract | Other",
  "set_asides": ["SDVOSB", "8(a)"] or [],
  "raw_text_preview": "First 500 characters of document..."
}}

Be thorough. Missing fields should be null, not omitted.
"""

INTAKE_SUMMARY_PROMPT = """Based on this extracted RFP metadata, write a concise 3-paragraph executive brief:
1. What this opportunity is (agency, program, funding)
2. Who is eligible and key requirements
3. Critical dates and recommended immediate actions

Metadata:
{metadata_json}

Write in a professional, actionable tone for a proposal manager reviewing this opportunity.
"""
