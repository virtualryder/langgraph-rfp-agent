"""
LangGraph graph assembly — RFP Response Agent workflow.

Graph topology:
  intake_agent
      │
      ├─[error]──► END
      │
      ▼
  [RAG + Web Research run in parallel via Send]
      │
  compliance_agent
      │
      ▼
  drafting_agent
      │
      ▼
  scoring_agent          ← pre-scores proposal BEFORE human review
      │
      ▼
  reviewer_node          ← HUMAN-IN-THE-LOOP INTERRUPT
      │
      ├─[revision]──► drafting_agent
      │
      └─[approved]──► output_agent
                            │
                           END

LangSmith tracing is enabled automatically via LANGSMITH_API_KEY env var.
"""

import os
from typing import Any

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from graph.state import RFPState
from graph.nodes import (
    make_intake_node,
    make_rag_node,
    make_web_research_node,
    make_compliance_node,
    make_drafting_node,
    make_scoring_node,
    make_output_node,
    reviewer_node,
)
from graph.edges import route_after_intake, route_after_review
from rag.vectorstore import get_vectorstore, ingest_knowledge_base


def build_graph(
    openai_api_key: str | None = None,
    tavily_api_key: str | None = None,
    temperature: float = 0.0,
    model: str = "gpt-4o",
    force_reingest: bool = False,
    enable_checkpointing: bool = True,
) -> tuple[Any, MemorySaver | None]:
    """
    Build and compile the RFP Response Agent LangGraph.

    Args:
        openai_api_key: OpenAI API key (defaults to OPENAI_API_KEY env)
        tavily_api_key: Tavily API key (defaults to TAVILY_API_KEY env)
        temperature: LLM temperature (0 = deterministic, recommended)
        model: OpenAI model ID
        force_reingest: Re-ingest knowledge base even if already loaded
        enable_checkpointing: Enable MemorySaver for human-in-the-loop

    Returns:
        (compiled_graph, checkpointer) tuple
    """
    # ── Configure API keys ────────────────────────────────────────────────────
    if openai_api_key:
        os.environ["OPENAI_API_KEY"] = openai_api_key
    if tavily_api_key:
        os.environ["TAVILY_API_KEY"] = tavily_api_key

    # ── LangSmith tracing (automatic if env vars set) ─────────────────────────
    if os.environ.get("LANGSMITH_API_KEY"):
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_PROJECT", "rfp-response-agent")
        print("[Graph] LangSmith tracing enabled.")
    else:
        print("[Graph] LangSmith not configured. Set LANGSMITH_API_KEY for traces.")

    # ── Initialize LLM ────────────────────────────────────────────────────────
    llm = ChatOpenAI(model=model, temperature=temperature)

    # ── Initialize RAG vectorstore ────────────────────────────────────────────
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = ingest_knowledge_base(embeddings=embeddings, force_reingest=force_reingest)

    # ── Build node functions ──────────────────────────────────────────────────
    intake_node = make_intake_node(llm)
    rag_node = make_rag_node(llm, vectorstore)
    web_node = make_web_research_node(llm)
    compliance_node = make_compliance_node(llm)
    drafting_node = make_drafting_node(llm)
    scoring_node = make_scoring_node(llm)
    output_node = make_output_node(llm)

    # ── Assemble graph ────────────────────────────────────────────────────────
    workflow = StateGraph(RFPState)

    # Add nodes
    workflow.add_node("intake_agent", intake_node)
    workflow.add_node("rag_agent", rag_node)
    workflow.add_node("web_research_agent", web_node)
    workflow.add_node("compliance_agent", compliance_node)
    workflow.add_node("drafting_agent", drafting_node)
    workflow.add_node("scoring_agent", scoring_node)
    workflow.add_node("reviewer_node", reviewer_node)
    workflow.add_node("output_agent", output_node)

    # Set entry point
    workflow.set_entry_point("intake_agent")

    # Intake → conditional (error or RAG)
    workflow.add_conditional_edges(
        "intake_agent",
        route_after_intake,
        {
            "rag_agent": "rag_agent",
            "error": END,
        },
    )

    # RAG → Web Research → Compliance (sequential, each adds to state)
    # Note: RAG and Web Research could run in parallel via Send() for production.
    # Sequential here for simplicity and observability.
    workflow.add_edge("rag_agent", "web_research_agent")
    workflow.add_edge("web_research_agent", "compliance_agent")

    # Compliance → Drafting (always — let human make go/no-go call)
    workflow.add_edge("compliance_agent", "drafting_agent")

    # Drafting → Scoring (pre-review AI scoring)
    workflow.add_edge("drafting_agent", "scoring_agent")

    # Scoring → Human Review (INTERRUPT POINT)
    workflow.add_edge("scoring_agent", "reviewer_node")

    # Human Review → Output or back to Drafting
    workflow.add_conditional_edges(
        "reviewer_node",
        route_after_review,
        {
            "output_agent": "output_agent",
            "drafting_agent": "drafting_agent",
        },
    )

    # Output → END
    workflow.add_edge("output_agent", END)

    # ── Compile with checkpointing ────────────────────────────────────────────
    checkpointer = None
    if enable_checkpointing:
        checkpointer = MemorySaver()
        # interrupt_before=["reviewer_node"] enables the human-in-the-loop pause
        compiled = workflow.compile(
            checkpointer=checkpointer,
            interrupt_before=["reviewer_node"],
        )
    else:
        compiled = workflow.compile()

    print("[Graph] RFP Response Agent graph compiled successfully.")
    print(f"[Graph] Nodes: intake → rag → web_research → compliance → drafting → scoring → reviewer → output")

    return compiled, checkpointer


def get_graph_image(graph) -> bytes | None:
    """Generate a PNG visualization of the graph topology."""
    try:
        return graph.get_graph().draw_mermaid_png()
    except Exception:
        return None


def run_graph(
    graph,
    rfp_text: str,
    org_name: str,
    org_capabilities: str,
    user_notes: str = "",
    thread_id: str = "rfp-session-1",
) -> dict[str, Any]:
    """
    Convenience function to start a graph run with initial state.

    Returns the state after the first interrupt (at reviewer_node).
    Call graph.invoke(None, config) to resume after human approval.
    """
    config = {"configurable": {"thread_id": thread_id}}

    initial_state: RFPState = {
        "rfp_raw_text": rfp_text,
        "org_name": org_name,
        "org_capabilities_summary": org_capabilities,
        "user_notes": user_notes,
        "review_status": "pending",
        "rag_results": [],
        "web_results": [],
        "compliance_items": [],
        "errors": [],
        "messages": [],
        "current_node": "start",
    }

    # Run until interrupt (reviewer_node)
    result = graph.invoke(initial_state, config=config)
    return result
