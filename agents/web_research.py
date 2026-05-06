"""
Web Research Agent — Tavily-powered agency background research.

Input:  rfp_metadata
Output: web_results, agency_background, recent_awards
"""

import json
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

from graph.state import RFPState


AGENCY_SYNTHESIS_PROMPT = """You are a research analyst preparing a briefing for a proposal team.

OPPORTUNITY: {title}
AGENCY: {agency}
PROGRAM: {program_office}

WEB RESEARCH RESULTS:
{web_content}

Write a 3-paragraph agency/program background briefing:
1. Agency mission and recent priorities (cite sources as [Source: URL])
2. This specific program's goals and history of awards
3. What this means for our proposal strategy (tone, emphasis, differentiators)

Be specific. Reference actual data from the search results. Keep under 400 words.
"""


def web_research_agent(state: RFPState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Research issuing agency using Tavily web search.

    Runs 3-4 targeted searches:
      1. Agency + program background
      2. Recent awards from this program
      3. Agency priorities / strategic plan
      4. Competitive landscape (who else applies)
    """
    print("[Web Research Agent] Starting agency research...")

    metadata = state.get("rfp_metadata", {})
    agency = metadata.get("issuing_agency", "")
    program = metadata.get("program_office", "")
    title = metadata.get("title", "")

    if not agency:
        return {
            "web_results": [],
            "agency_background": "No agency identified — web research skipped.",
            "recent_awards": [],
            "current_node": "web_research_agent",
        }

    # Import Tavily here (optional dependency — graceful fallback)
    try:
        from tavily import TavilyClient
        import os
        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        use_tavily = True
    except (ImportError, KeyError):
        print("[Web Research Agent] Tavily not available — using simulated research.")
        use_tavily = False

    web_results = []

    if use_tavily:
        queries = [
            f"{agency} {program} grant program priorities 2024 2025",
            f"{agency} {program} recent awards recipients",
            f"{title} NOFO requirements eligibility",
        ]

        for query in queries:
            try:
                results = client.search(
                    query=query,
                    max_results=3,
                    include_raw_content=False,
                )
                for r in results.get("results", []):
                    web_results.append({
                        "query": query,
                        "title": r.get("title", ""),
                        "url": r.get("url", ""),
                        "snippet": r.get("content", "")[:500],
                        "relevance_score": r.get("score", 0.5),
                    })
            except Exception as e:
                print(f"[Web Research Agent] Tavily query failed: {e}")
    else:
        # Simulated results for demo/offline mode
        web_results = _simulated_research(agency, program, title)

    if not web_results:
        return {
            "web_results": [],
            "agency_background": f"Unable to retrieve background on {agency}. Manual research recommended.",
            "recent_awards": [],
            "current_node": "web_research_agent",
        }

    # Synthesize agency background
    web_content = "\n\n".join(
        f"**{r['title']}** ({r['url']})\n{r['snippet']}"
        for r in web_results[:8]
    )

    try:
        response = llm.invoke([
            SystemMessage(content="You are a research analyst briefing a proposal team."),
            HumanMessage(content=AGENCY_SYNTHESIS_PROMPT.format(
                title=title,
                agency=agency,
                program_office=program,
                web_content=web_content,
            )),
        ])
        agency_background = response.content.strip()
    except Exception as e:
        agency_background = f"Agency: {agency}\n\nResearch retrieved {len(web_results)} sources. LLM synthesis failed: {e}"

    # Extract recent awards mentions
    recent_awards = _extract_award_mentions(web_results)

    print(f"[Web Research Agent] Found {len(web_results)} results, synthesized background.")

    return {
        "web_results": web_results,
        "agency_background": agency_background,
        "recent_awards": recent_awards,
        "current_node": "web_research_agent",
    }


def _extract_award_mentions(web_results: list[dict]) -> list[dict]:
    """Extract mentions of award recipients from web search snippets."""
    awards = []
    award_pattern = re.compile(
        r"awarded?\s+\$?([\d,.]+\s*(?:million|M|K|thousand)?)\s+(?:to|grant(?:ed)?\s+to)\s+([A-Z][^.]+?)(?:\.|,|\s+to)",
        re.IGNORECASE,
    )
    for r in web_results:
        for match in award_pattern.finditer(r.get("snippet", "")):
            awards.append({
                "amount": match.group(1),
                "recipient": match.group(2).strip(),
                "source": r.get("url", ""),
            })
    return awards[:10]


def _simulated_research(agency: str, program: str, title: str) -> list[dict]:
    """Return simulated web results for offline/demo mode."""
    return [
        {
            "query": f"{agency} priorities",
            "title": f"{agency} Strategic Plan 2024-2026",
            "url": f"https://www.{agency.lower().replace(' ', '')}.gov/strategic-plan",
            "snippet": (
                f"{agency} has identified community resilience, equity, and climate adaptation "
                f"as core priorities for fiscal years 2024-2026. The {program} program focuses on "
                f"building capacity at the state and local level through competitive grants."
            ),
            "relevance_score": 0.85,
        },
        {
            "query": f"{program} recent awards",
            "title": f"{program} FY2024 Award Announcements",
            "url": f"https://www.grants.gov/search-grants?agency={agency.replace(' ', '+')}",
            "snippet": (
                f"In FY2024, {agency} awarded over $250M through the {program} program to 45 recipients "
                f"across 32 states. Awards ranged from $500K to $15M. Nonprofit organizations and "
                f"state agencies were the most common award recipients."
            ),
            "relevance_score": 0.90,
        },
        {
            "query": title,
            "title": f"grants.gov: {title}",
            "url": "https://www.grants.gov/search-grants",
            "snippet": (
                f"This funding opportunity is part of {agency}'s effort to strengthen {program}. "
                f"Applicants should demonstrate measurable outcomes, strong community partnerships, "
                f"and alignment with the agency's equity and climate resilience goals."
            ),
            "relevance_score": 0.88,
        },
    ]
