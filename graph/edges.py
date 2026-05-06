"""
Conditional routing logic for the RFP Response Agent graph.

Routing decisions:
  - After compliance: route to error if no-go and user has configured strict mode
  - After reviewer: route to drafting (revision) or output (approved)
  - Error handling: route to a graceful error terminal
"""

from typing import Literal

from graph.state import RFPState


def route_after_intake(state: RFPState) -> Literal["rag_agent", "error"]:
    """Route after intake — proceed if successful, error if parsing failed."""
    if state.get("intake_status") == "error":
        return "error"
    return "rag_agent"


def route_after_compliance(
    state: RFPState,
    strict_no_go: bool = False,
) -> Literal["drafting_agent", "scoring_agent", "end"]:
    """
    Route after compliance check.

    In strict mode: stop if no-go (saves cost, prevents wasted drafting).
    In normal mode: always proceed to drafting (let human decide).
    """
    if strict_no_go and state.get("go_no_go_recommendation") == "no-go":
        return "end"
    return "drafting_agent"


def route_after_review(
    state: RFPState,
) -> Literal["output_agent", "drafting_agent"]:
    """
    Route after human review.

    - Approved → output_agent (assemble final report)
    - Revision requested → drafting_agent (regenerate with reviewer feedback)
    """
    review_status = state.get("review_status", "pending")

    if review_status == "approved":
        return "output_agent"
    elif review_status == "revision_requested":
        return "drafting_agent"
    else:
        # Still pending — this shouldn't happen in normal flow
        # (the interrupt handles the wait), but return output as fallback
        return "output_agent"
