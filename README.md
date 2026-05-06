# AI Grant & RFP Response Assistant

**Production-ready agentic workflow for analyzing government grants, NOFOs, and RFPs.**

Built for forward-deployed AI architects and AI solutions engineers who need portfolio projects that reflect real enterprise complexity — not generic chatbots.

---

## What This Demonstrates

| Capability | Implementation |
|---|---|
| Stateful multi-agent orchestration | LangGraph with typed state |
| Document intelligence | PDF/DOCX extraction, structured metadata |
| RAG over internal knowledge | ChromaDB + LangChain retrieval |
| Real-time web research | Tavily with citations |
| Structured reasoning | AI compliance checking + pre-scoring |
| Human-in-the-loop | LangGraph interrupt gate |
| Full observability | LangSmith tracing per node |
| Reproducible output | Markdown + HTML reports with citations |

---

## Agent Workflow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    RFP Response Agent — LangGraph                       │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  [Upload RFP/NOFO PDF]                                                  │
│         │                                                               │
│         ▼                                                               │
│  ┌─────────────┐   error                                                │
│  │ intake_agent│──────────────────► END                                 │
│  │             │                                                         │
│  │ • Parse PDF │                                                         │
│  │ • Extract   │                                                         │
│  │   metadata  │                                                         │
│  └──────┬──────┘                                                        │
│         │ success                                                        │
│         ▼                                                               │
│  ┌─────────────┐                                                        │
│  │  rag_agent  │  ← ChromaDB semantic search                           │
│  │             │    (past proposals, boilerplate,                       │
│  │  • Search   │     pricing, capabilities)                            │
│  │    internal │                                                         │
│  │    KB       │                                                         │
│  └──────┬──────┘                                                        │
│         │                                                               │
│         ▼                                                               │
│  ┌──────────────────┐                                                   │
│  │web_research_agent│  ← Tavily real-time search                       │
│  │                  │    (agency background, recent                     │
│  │ • Agency profile │     awards, competitive intel)                   │
│  │ • Recent awards  │                                                   │
│  │ • Strategy input │                                                   │
│  └──────┬───────────┘                                                  │
│         │                                                               │
│         ▼                                                               │
│  ┌──────────────────┐                                                   │
│  │ compliance_agent │  ← Checks eligibility, certs,                   │
│  │                  │    deadlines, set-asides                          │
│  │ • Scorecard      │                                                   │
│  │ • Go/No-Go rec.  │                                                   │
│  └──────┬───────────┘                                                  │
│         │                                                               │
│         ▼                                                               │
│  ┌──────────────────┐                                                   │
│  │  drafting_agent  │  ← Generates win themes,                         │
│  │                  │    response outline, exec summary                 │
│  │ • Win themes     │                                                   │
│  │ • Outline        │                                                   │
│  │ • Exec summary   │                                                   │
│  └──────┬───────────┘                                                  │
│         │                                                               │
│         ▼                                                               │
│  ┌──────────────────┐                                                   │
│  │  scoring_agent   │  ← AI pre-scores proposal vs criteria            │
│  │                  │    before human sees it                           │
│  │ • Section scores │                                                   │
│  │ • Fit score/100  │                                                   │
│  │ • Improvements   │                                                   │
│  └──────┬───────────┘                                                  │
│         │                                                               │
│         ▼                                                               │
│  ┌──────────────────┐                                                   │
│  │  reviewer_node   │  ◄── HUMAN-IN-THE-LOOP INTERRUPT                 │
│  │                  │                                                   │
│  │ [Streamlit UI]   │  Human reviews draft analysis,                   │
│  │ • Approve ──────────────────────────────────┐                       │
│  │ • Request        │                           │                       │
│  │   revisions ─────────► drafting_agent        │                       │
│  └──────────────────┘                           │                       │
│                                                 ▼                       │
│                                        ┌────────────────┐              │
│                                        │  output_agent  │              │
│                                        │                │              │
│                                        │ • Final report │              │
│                                        │ • Citations    │              │
│                                        │ • HTML export  │              │
│                                        └───────┬────────┘              │
│                                                │                       │
│                                               END                       │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Stack

| Layer | Technology |
|---|---|
| Agent Orchestration | **LangGraph** 0.2+ (stateful, interrupt-capable) |
| LLM | **OpenAI GPT-4o** via LangChain |
| Vector Store | **ChromaDB** with text-embedding-3-small |
| Web Research | **Tavily** (AI-optimized search with citations) |
| Observability | **LangSmith** (per-node tracing, token usage) |
| Document Parsing | **pdfplumber**, python-docx, unstructured |
| Frontend | **Streamlit** |
| Testing | **pytest** with mock LLM |

---

## Quick Start

```bash
# 1. Clone / navigate to this folder
cd "01-rfp-response-agent"

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API keys
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY at minimum
# Add TAVILY_API_KEY for web research
# Add LANGSMITH_API_KEY for observability

# 5. Run the app
streamlit run app.py
```

---

## Project Structure

```
01-rfp-response-agent/
├── app.py                          # Streamlit frontend (main entry point)
├── requirements.txt
├── .env.example
│
├── graph/
│   ├── state.py                    # RFPState TypedDict (single state schema)
│   ├── nodes.py                    # Node wrappers (inject LLM/vectorstore)
│   ├── edges.py                    # Conditional routing logic
│   └── graph.py                    # LangGraph assembly + compile
│
├── agents/
│   ├── intake.py                   # PDF/DOCX parsing + metadata extraction
│   ├── rag_agent.py                # ChromaDB semantic search
│   ├── web_research.py             # Tavily research + synthesis
│   ├── compliance.py               # Requirement checking + go/no-go
│   ├── drafting.py                 # Win themes + outline + exec summary
│   ├── scoring.py                  # Pre-review AI scoring (7th agent)
│   └── output.py                   # Final report assembly + HTML
│
├── rag/
│   ├── vectorstore.py              # ChromaDB setup + knowledge base ingestion
│   └── retriever.py                # Multi-query RAG retrieval + MMR
│
├── prompts/
│   ├── intake_prompt.py
│   ├── compliance_prompt.py
│   ├── drafting_prompt.py
│   └── output_prompt.py
│
├── utils/
│   ├── document_parser.py          # PDF/DOCX extraction, chunking, cleaning
│   └── citations.py                # Citation tracking and formatting
│
├── data/
│   ├── sample_rfps/
│   │   └── FEMA_BRIC_FY2025_NOFO.txt    # Realistic FEMA BRIC NOFO sample
│   ├── knowledge_base/
│   │   ├── past_proposals/              # Winning proposal excerpts
│   │   ├── boilerplate/                 # Reusable section templates
│   │   ├── pricing_notes/               # Indirect cost rates, salary guides
│   │   ├── org_capabilities/            # Org profile, certifications, team
│   │   └── compliance/                  # SAM.gov, certifications reference
│   └── chroma_db/                       # Persisted vector store (gitignored)
│
└── tests/
    └── test_graph.py                    # pytest suite (no API keys needed)
```

---

## Sample Data

The `data/knowledge_base/` directory ships with realistic (but fictional) sample documents for **North Shore University** — a composite of common public research university characteristics:

| File | What It Contains |
|---|---|
| `org_capabilities/northshore_university_profile.txt` | Full capability statement with past performance, certifications, key personnel |
| `past_proposals/fema_hmgp_2022_excerpt.txt` | Winning FEMA HMGP proposal excerpts (executive summary, technical, budget) |
| `boilerplate/executive_summary_templates.txt` | Reusable executive summary templates for 3 proposal types |
| `pricing_notes/indirect_cost_guidance.txt` | Fringe rates, indirect cost guidance, federal budget rules |
| `compliance/sam_gov_certifications.txt` | SAM.gov registrations, certifications, audit history |

The `data/sample_rfps/` directory contains:
- `FEMA_BRIC_FY2025_NOFO.txt` — Realistic FEMA Building Resilient Infrastructure and Communities NOFO

---

## How Human-in-the-Loop Works

LangGraph's `interrupt_before=["reviewer_node"]` creates a **durable pause point**:

1. Graph runs through scoring_agent → pauses
2. Streamlit displays full draft analysis to human reviewer
3. Human adds comments → clicks Approve or Request Revisions
4. `graph.update_state()` injects the decision into state
5. `graph.invoke(None, config)` resumes from the interrupt point
6. If approved → output_agent runs → final report
7. If revision requested → loops back to drafting_agent

The entire state is checkpointed in `MemorySaver` at each node — this is the foundation for production persistence (swap MemorySaver for PostgresSaver or RedisSaver).

---

## LangSmith Observability

When `LANGSMITH_API_KEY` is set, every run produces:
- Per-node latency and token usage
- Full input/output for every LLM call
- RAG retrieval scores and chunks returned
- State snapshot at each node boundary
- Human interrupt event and resume event

This is the observability story that enterprise customers ask about in AI architecture reviews.

---

## Extending This Project

**Add more org profiles:**
Drop `.txt` or `.pdf` files into `data/knowledge_base/` subdirectories and check "Re-ingest KB" in the UI.

**Connect to Salesforce/Notion/Google Drive:**
Replace file-based knowledge base with LangChain document loaders for your data source.

**Add PostgreSQL/pgvector:**
Swap `ChromaDB` for `langchain-postgres` with pgvector for production-scale RAG.

**Add a FastAPI backend:**
Use `api.py` (not included in v1) to expose the graph as an API for a Next.js frontend.

**Deploy to LangGraph Cloud:**
The graph is structured to be LangGraph Cloud-compatible — add `langgraph.json` config and deploy.

---

## Why This Matters for FDE Roles

This project demonstrates the complete AI architect skillset for forward-deployed roles:

1. **Document intelligence** — not just "ask a PDF questions" but structured extraction with fallbacks
2. **Multi-agent orchestration** — real state management, routing logic, error handling
3. **RAG that works** — multi-query retrieval, MMR diversity, citation tracking
4. **Agentic safety** — human approval gates, go/no-go logic, compliance checking
5. **Observability** — LangSmith traces as a first-class feature, not an afterthought
6. **Production patterns** — checkpointing, error states, fallback logic, cost controls

---

*Part of the "Production-Ready Agentic Workflow Templates" portfolio series.*
*Stack: LangGraph · LangChain · LangSmith · Tavily · ChromaDB · OpenAI GPT-4o · Streamlit*
