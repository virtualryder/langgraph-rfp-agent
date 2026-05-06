"""
RAG Agent — search internal knowledge base for relevant past proposals,
boilerplate, pricing notes, and capability statements.

Input:  rfp_metadata, vectorstore
Output: rag_results, rag_summary
"""

from typing import Any

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from langchain_chroma import Chroma

from graph.state import RFPState
from rag.retriever import retrieve_for_rfp, summarize_rag_results


RAG_SYNTHESIS_PROMPT = """You are a proposal manager reviewing internal knowledge base content for an RFP response.

RFP OPPORTUNITY: {title} | {agency}
EVALUATION CRITERIA: {criteria}

RETRIEVED INTERNAL CONTENT:
{retrieved_content}

Summarize what internal content is available to support this proposal:
1. What past proposal content is directly reusable?
2. What capability statements are relevant?
3. What pricing/cost data is available?
4. What gaps exist that require new content?

Be specific about which documents to use. Keep it under 300 words.
"""


def rag_agent(state: RFPState, llm: ChatOpenAI, vectorstore: Chroma) -> dict[str, Any]:
    """
    LangGraph node: Retrieve relevant internal knowledge base content.

    Uses multiple targeted queries based on RFP metadata to surface
    the most relevant past proposals, boilerplate, and pricing notes.
    """
    print("[RAG Agent] Searching internal knowledge base...")

    metadata = state.get("rfp_metadata", {})

    # Run targeted retrieval
    results = retrieve_for_rfp(metadata, vectorstore)

    if not results:
        print("[RAG Agent] No internal content found.")
        return {
            "rag_results": [],
            "rag_summary": "No relevant internal content found in knowledge base. All proposal content will need to be written fresh.",
            "current_node": "rag_agent",
        }

    print(f"[RAG Agent] Retrieved {len(results)} relevant chunks.")

    # Synthesize what was found
    retrieved_text = "\n\n---\n\n".join(
        f"[{r['category'].upper()} | {r['source']}]\n{r['content']}"
        for r in results[:10]  # Top 10 for synthesis
    )

    criteria_str = ", ".join(
        c.get("criterion", "") for c in metadata.get("evaluation_criteria", [])
    ) or "Not specified"

    try:
        response = llm.invoke([
            SystemMessage(content="You are a senior proposal manager with deep knowledge of government grants."),
            HumanMessage(content=RAG_SYNTHESIS_PROMPT.format(
                title=metadata.get("title", "Unknown"),
                agency=metadata.get("issuing_agency", "Unknown"),
                criteria=criteria_str,
                retrieved_content=retrieved_text,
            )),
        ])
        rag_summary = response.content.strip()
    except Exception as e:
        rag_summary = summarize_rag_results(results)
        print(f"[RAG Agent] Synthesis LLM error, using fallback: {e}")

    return {
        "rag_results": results,
        "rag_summary": rag_summary,
        "current_node": "rag_agent",
    }
