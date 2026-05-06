"""
LangGraph node wrappers — bind agents to graph-compatible callables.

Each node function:
  1. Receives the full RFPState
  2. Calls the underlying agent
  3. Returns a partial state dict (LangGraph merges it)

Nodes are configured at graph build time with dependencies (LLM, vectorstore)
injected via functools.partial.
"""

import functools
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma

from graph.state import RFPState
from agents.intake import intake_agent
from agents.rag_agent import rag_agent
from agents.web_research import web_research_agent
from agents.compliance import compliance_agent
from agents.drafting import drafting_agent
from agents.scoring import scoring_agent
from agents.output import output_agent


def make_intake_node(llm: ChatOpenAI):
    """Create the intake node function with LLM injected."""
    def node(state: RFPState) -> dict[str, Any]:
        return intake_agent(state, llm)
    node.__name__ = "intake_agent"
    return node


def make_rag_node(llm: ChatOpenAI, vectorstore: Chroma):
    """Create the RAG node with LLM and vectorstore injected."""
    def node(state: RFPState) -> dict[str, Any]:
        return rag_agent(state, llm, vectorstore)
    node.__name__ = "rag_agent"
    return node


def make_web_research_node(llm: ChatOpenAI):
    """Create the web research node with LLM injected."""
    def node(state: RFPState) -> dict[str, Any]:
        return web_research_agent(state, llm)
    node.__name__ = "web_research_agent"
    return node


def make_compliance_node(llm: ChatOpenAI):
    """Create the compliance node with LLM injected."""
    def node(state: RFPState) -> dict[str, Any]:
        return compliance_agent(state, llm)
    node.__name__ = "compliance_agent"
    return node


def make_drafting_node(llm: ChatOpenAI):
    """Create the drafting node with LLM injected."""
    def node(state: RFPState) -> dict[str, Any]:
        return drafting_agent(state, llm)
    node.__name__ = "drafting_agent"
    return node


def make_scoring_node(llm: ChatOpenAI):
    """Create the scoring node with LLM injected."""
    def node(state: RFPState) -> dict[str, Any]:
        return scoring_agent(state, llm)
    node.__name__ = "scoring_agent"
    return node


def reviewer_node(state: RFPState) -> dict[str, Any]:
    """
    Human-in-the-loop interrupt node.

    LangGraph will PAUSE execution here and wait for human input.
    The Streamlit UI polls for this pause, displays the draft,
    and sends back the reviewer's decision via graph.update_state().

    This node itself does nothing — it's the interrupt() call in
    graph.py that creates the pause.
    """
    review_status = state.get("review_status", "pending")

    if review_status == "approved":
        print("[Reviewer Node] Approved — proceeding to output.")
    elif review_status == "revision_requested":
        print("[Reviewer Node] Revision requested — routing back to drafting.")
    else:
        print("[Reviewer Node] Awaiting human review...")

    return {"current_node": "reviewer_node"}


def make_output_node(llm: ChatOpenAI):
    """Create the output node with LLM injected."""
    def node(state: RFPState) -> dict[str, Any]:
        return output_agent(state, llm)
    node.__name__ = "output_agent"
    return node
