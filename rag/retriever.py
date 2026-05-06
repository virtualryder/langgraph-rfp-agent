"""
RAG Retrieval logic — semantic search over internal knowledge base.

Supports:
  - Filtered retrieval by category
  - MMR (Maximum Marginal Relevance) for diversity
  - Citation-aware result formatting
"""

from typing import Optional

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from rag.vectorstore import get_vectorstore


def retrieve_relevant_content(
    query: str,
    vectorstore: Optional[Chroma] = None,
    category_filter: Optional[str] = None,
    k: int = 6,
    use_mmr: bool = True,
) -> list[dict]:
    """
    Retrieve relevant chunks from the knowledge base.

    Args:
        query: The search query (e.g., "past performance FEMA resilience")
        vectorstore: Chroma instance (created if not provided)
        category_filter: One of "past_proposal", "boilerplate", "pricing",
                         "capability", "compliance", or None for all
        k: Number of results to return
        use_mmr: Use Maximum Marginal Relevance for diversity (recommended)

    Returns:
        List of RAGResult dicts with content, source, page, score, category
    """
    if vectorstore is None:
        vectorstore = get_vectorstore()

    search_kwargs = {"k": k}
    if category_filter:
        search_kwargs["filter"] = {"category": category_filter}

    if use_mmr:
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={**search_kwargs, "fetch_k": k * 3, "lambda_mult": 0.7},
        )
        docs = retriever.invoke(query)
    else:
        docs = vectorstore.similarity_search_with_score(query, **search_kwargs)
        docs = [doc for doc, _ in docs]

    results = []
    for doc in docs:
        meta = doc.metadata
        results.append({
            "content": doc.page_content,
            "source": meta.get("source", "Unknown"),
            "page": meta.get("page"),
            "score": meta.get("relevance_score", 0.8),
            "category": meta.get("category", "unknown"),
        })

    return results


def retrieve_for_rfp(
    rfp_metadata: dict,
    vectorstore: Optional[Chroma] = None,
) -> list[dict]:
    """
    Run multiple targeted retrieval queries based on RFP metadata.

    Searches for: past proposals by agency type, evaluation criteria content,
    capability statements, pricing, compliance boilerplate.
    """
    if vectorstore is None:
        vectorstore = get_vectorstore()

    all_results = []
    seen_sources = set()

    # Build targeted queries from RFP metadata
    queries = []

    if rfp_metadata.get("issuing_agency"):
        queries.append(f"past proposal {rfp_metadata['issuing_agency']} grant")

    if rfp_metadata.get("evaluation_criteria"):
        for criterion in rfp_metadata["evaluation_criteria"][:3]:
            queries.append(f"{criterion.get('criterion', '')} approach methodology")

    queries.append("organizational capability past performance")
    queries.append("budget narrative cost justification")
    queries.append("required certifications eligibility compliance")

    for query in queries:
        results = retrieve_relevant_content(query, vectorstore, k=4)
        for r in results:
            key = f"{r['source']}:{r.get('page', 0)}"
            if key not in seen_sources:
                seen_sources.add(key)
                all_results.append(r)

    return all_results[:20]  # Cap total results


def summarize_rag_results(results: list[dict]) -> str:
    """Create a brief summary of what was found in the knowledge base."""
    if not results:
        return "No relevant internal content found."

    by_category: dict[str, list] = {}
    for r in results:
        cat = r.get("category", "other")
        by_category.setdefault(cat, []).append(r["source"])

    lines = [f"Found {len(results)} relevant internal documents:"]
    labels = {
        "past_proposal": "Past Proposals",
        "boilerplate": "Reusable Boilerplate",
        "pricing": "Pricing Notes",
        "capability": "Capability Statements",
        "compliance": "Compliance Templates",
    }
    for cat, sources in by_category.items():
        label = labels.get(cat, cat.title())
        unique = list(dict.fromkeys(sources))
        lines.append(f"  - {label}: {', '.join(unique[:3])}" + (f" (+{len(unique)-3} more)" if len(unique) > 3 else ""))

    return "\n".join(lines)
