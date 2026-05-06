"""Citation tracking and formatting utilities."""

from typing import Optional
import re


def format_citation(source: str, page: Optional[int] = None, section: Optional[str] = None) -> str:
    """Format a citation string consistently."""
    parts = [source]
    if section:
        parts.append(f"§{section}")
    if page:
        parts.append(f"p.{page}")
    return "[Source: " + ", ".join(parts) + "]"


def extract_citations_from_text(text: str) -> list[str]:
    """Pull all [Source: ...] citations from generated text."""
    pattern = r"\[Source:[^\]]+\]"
    return re.findall(pattern, text)


def build_citation_list(rag_results: list[dict], web_results: list[dict]) -> list[dict]:
    """
    Build a unified citation reference list from RAG and web results.

    Returns list of citation dicts with id, type, source, url (if web).
    """
    citations = []
    seen = set()

    for i, r in enumerate(rag_results):
        key = r.get("source", f"internal-{i}")
        if key not in seen:
            seen.add(key)
            citations.append({
                "id": f"INT-{len([c for c in citations if c['type']=='internal'])+1:02d}",
                "type": "internal",
                "source": r.get("source", "Internal document"),
                "category": r.get("category", "knowledge_base"),
                "page": r.get("page"),
                "url": None,
            })

    for i, r in enumerate(web_results):
        key = r.get("url", f"web-{i}")
        if key not in seen:
            seen.add(key)
            citations.append({
                "id": f"WEB-{len([c for c in citations if c['type']=='web'])+1:02d}",
                "type": "web",
                "source": r.get("title", "Web source"),
                "category": "web_research",
                "page": None,
                "url": r.get("url"),
            })

    return citations


def format_citation_list_md(citations: list[dict]) -> str:
    """Format citation list as Markdown."""
    if not citations:
        return "_No citations recorded._"

    lines = []
    for c in citations:
        ref = f"**[{c['id']}]** {c['source']}"
        if c.get("page"):
            ref += f", p.{c['page']}"
        if c.get("url"):
            ref += f" — [{c['url']}]({c['url']})"
        lines.append(ref)

    return "\n".join(lines)
