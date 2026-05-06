"""
AI Grant & RFP Response Assistant
Built with LangGraph · LangChain · LangSmith · Tavily · ChromaDB · OpenAI GPT-4o

This is a production-ready agentic workflow for analyzing RFPs/NOFOs and generating
structured response briefs with citations, compliance checklists, and human approval gates.

Portfolio project demonstrating:
  - Stateful multi-agent orchestration (LangGraph)
  - RAG over internal knowledge base (ChromaDB)
  - Real-time web research with citations (Tavily)
  - AI pre-scoring before human review
  - Human-in-the-loop approval gate (LangGraph interrupt)
  - Full observability via LangSmith traces
"""

import os
import uuid
import json
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI RFP Response Assistant",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: 700; color: #1e3a5f;
                   border-bottom: 3px solid #4a90d9; padding-bottom: 0.5rem; }
    .section-header { font-size: 1.2rem; font-weight: 600; color: #2c5282;
                      padding: 0.5rem 0; border-left: 4px solid #4a90d9;
                      padding-left: 0.75rem; margin: 1rem 0; }
    .status-card { padding: 1rem; border-radius: 8px; margin: 0.5rem 0; }
    .status-go { background: #f0fff4; border: 1px solid #68d391; color: #276749; }
    .status-no-go { background: #fff5f5; border: 1px solid #fc8181; color: #c53030; }
    .status-conditional { background: #fffbeb; border: 1px solid #f6e05e; color: #744210; }
    .agent-step { padding: 0.4rem 0.8rem; background: #ebf8ff; border-radius: 6px;
                  border-left: 3px solid #4299e1; margin: 0.3rem 0; font-size: 0.9rem; }
    .agent-step.done { background: #f0fff4; border-left-color: #48bb78; }
    .agent-step.active { background: #fef3c7; border-left-color: #f6ad55; animation: pulse 1.5s infinite; }
    @keyframes pulse { 0% { opacity: 1; } 50% { opacity: 0.6; } 100% { opacity: 1; } }
    .citation-tag { background: #e2e8f0; color: #2d3748; padding: 2px 8px;
                    border-radius: 12px; font-size: 0.8rem; display: inline-block; margin: 2px; }
    .score-bar { height: 8px; border-radius: 4px; background: #e2e8f0; margin: 4px 0; }
    .score-fill { height: 100%; border-radius: 4px; transition: width 0.5s; }
    .score-high { background: #48bb78; }
    .score-medium { background: #f6ad55; }
    .score-low { background: #fc8181; }
</style>
""", unsafe_allow_html=True)

# ─── Session state initialization ─────────────────────────────────────────────
def init_session():
    defaults = {
        "graph": None,
        "checkpointer": None,
        "thread_id": None,
        "graph_state": None,
        "run_stage": "setup",  # setup | running | awaiting_review | complete | error
        "agent_log": [],
        "openai_key": os.environ.get("OPENAI_API_KEY", ""),
        "tavily_key": os.environ.get("TAVILY_API_KEY", ""),
        "langsmith_key": os.environ.get("LANGSMITH_API_KEY", ""),
        "org_name": "North Shore University",
        "org_capabilities": "",
        "user_notes": "",
        "rfp_text": "",
        "rfp_filename": "",
        "error_message": "",
        "reviewer_comments": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()

# ─── Sidebar: Configuration ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    with st.expander("API Keys", expanded=not st.session_state.openai_key):
        key = st.text_input("OpenAI API Key", value=st.session_state.openai_key,
                            type="password", key="openai_key_input",
                            help="Required. Get at platform.openai.com")
        if key:
            st.session_state.openai_key = key
            os.environ["OPENAI_API_KEY"] = key

        tavily = st.text_input("Tavily API Key", value=st.session_state.tavily_key,
                               type="password", key="tavily_key_input",
                               help="Optional. Get at app.tavily.com for live web research.")
        if tavily:
            st.session_state.tavily_key = tavily
            os.environ["TAVILY_API_KEY"] = tavily

        langsmith = st.text_input("LangSmith API Key", value=st.session_state.langsmith_key,
                                  type="password", key="langsmith_key_input",
                                  help="Optional. Get at smith.langchain.com for tracing.")
        if langsmith:
            st.session_state.langsmith_key = langsmith
            os.environ["LANGSMITH_API_KEY"] = langsmith
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            os.environ["LANGCHAIN_PROJECT"] = "rfp-response-agent"

    st.markdown("---")
    model = st.selectbox("LLM Model", ["gpt-4o", "gpt-4o-mini"],
                         help="gpt-4o = best quality | gpt-4o-mini = 10x cheaper")
    strict_mode = st.checkbox("Strict No-Go Mode",
                              help="Stop workflow immediately if compliance check recommends no-go")

    st.markdown("---")
    st.markdown("### About This Agent")
    st.markdown("""
**7-node LangGraph workflow:**
1. 📥 Intake Agent
2. 🔍 RAG Agent (ChromaDB)
3. 🌐 Web Research (Tavily)
4. ✅ Compliance Agent
5. ✏️ Drafting Agent
6. 📊 Scoring Agent
7. 👤 Human Review Gate
8. 📄 Output Agent

Built with: LangGraph · LangChain · LangSmith · Tavily · ChromaDB
    """)

    if st.session_state.langsmith_key:
        st.success("LangSmith tracing: ON")
    else:
        st.info("LangSmith tracing: OFF (add key above)")

# ─── Main content ─────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">📋 AI Grant & RFP Response Assistant</div>', unsafe_allow_html=True)
st.markdown("*Production-ready agentic workflow · Document intelligence · RAG · Citations · Human approval gates*")

# ─── Workflow progress indicator ──────────────────────────────────────────────
AGENT_STEPS = [
    ("intake_agent", "📥 Intake: Parse RFP/NOFO"),
    ("rag_agent", "🔍 RAG: Search Knowledge Base"),
    ("web_research_agent", "🌐 Web Research: Agency Background"),
    ("compliance_agent", "✅ Compliance Check"),
    ("drafting_agent", "✏️ Draft: Outline & Win Themes"),
    ("scoring_agent", "📊 AI Pre-Scoring"),
    ("reviewer_node", "👤 Human Review Gate"),
    ("output_agent", "📄 Final Report Assembly"),
]

def render_progress(current_node: str | None):
    st.markdown("#### Workflow Progress")
    cols = st.columns(len(AGENT_STEPS))
    for i, (node_id, label) in enumerate(AGENT_STEPS):
        with cols[i]:
            if current_node == node_id:
                st.markdown(f"🟡 **{label.split(': ')[0]}**")
            elif current_node and _node_is_done(node_id, current_node):
                st.markdown(f"✅ {label.split(': ')[0]}")
            else:
                st.markdown(f"⬜ {label.split(': ')[0]}")


def _node_is_done(node_id: str, current_node: str) -> bool:
    """Check if a node came before the current node in the workflow."""
    order = [s[0] for s in AGENT_STEPS]
    try:
        return order.index(node_id) < order.index(current_node)
    except ValueError:
        return False


# ─── STEP 1: Upload RFP ───────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">Step 1 — Upload RFP / NOFO Document</div>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    uploaded_file = st.file_uploader(
        "Upload RFP, NOFO, or Grant Solicitation",
        type=["pdf", "docx", "txt", "md"],
        help="Supports PDF, DOCX, and TXT. For best results, upload the full NOFO document.",
    )

    if uploaded_file:
        with st.spinner("Extracting document text..."):
            try:
                from utils.document_parser import extract_text_from_file, clean_text
                text = extract_text_from_file(uploaded_file.name, uploaded_file.read())
                text = clean_text(text)
                st.session_state.rfp_text = text
                st.session_state.rfp_filename = uploaded_file.name
                st.success(f"Extracted {len(text):,} characters from {uploaded_file.name}")
            except Exception as e:
                st.error(f"Could not parse document: {e}")

    # Option to use sample RFP
    sample_rfp_dir = Path("data/sample_rfps")
    sample_files = list(sample_rfp_dir.glob("*.txt")) if sample_rfp_dir.exists() else []
    if sample_files:
        st.markdown("**Or use a sample RFP:**")
        selected_sample = st.selectbox("Sample RFPs", ["(none)"] + [f.name for f in sample_files])
        if selected_sample != "(none)" and st.button("Load Sample"):
            sample_path = sample_rfp_dir / selected_sample
            text = sample_path.read_text(encoding="utf-8")
            st.session_state.rfp_text = text
            st.session_state.rfp_filename = selected_sample
            st.success(f"Loaded sample: {selected_sample} ({len(text):,} chars)")

with col2:
    if st.session_state.rfp_text:
        st.markdown("**Document Preview:**")
        st.text_area("First 800 chars", st.session_state.rfp_text[:800], height=200, disabled=True)


# ─── STEP 2: Organization Profile ────────────────────────────────────────────
st.markdown('<div class="section-header">Step 2 — Organization Profile</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    org_name = st.text_input("Organization Name", value=st.session_state.org_name,
                             placeholder="e.g., North Shore University")
    st.session_state.org_name = org_name

with col2:
    user_notes = st.text_area("Analyst Notes (optional)",
                              value=st.session_state.user_notes,
                              placeholder="Any context: strategic priorities, team constraints, must-win reasons...",
                              height=100)
    st.session_state.user_notes = user_notes

org_capabilities = st.text_area(
    "Organization Capabilities Summary",
    value=st.session_state.org_capabilities,
    placeholder=(
        "Paste your capability statement or org description here. "
        "The agent will also search the knowledge base automatically. "
        "Example: 'Public R2 university, 18K students, $47M annual grant portfolio, "
        "SAM.gov registered, clean audit record, FEMA HMGP experience...'"
    ),
    height=120,
)
st.session_state.org_capabilities = org_capabilities

# Note about knowledge base
kb_path = Path("data/knowledge_base")
kb_docs = list(kb_path.rglob("*.txt")) + list(kb_path.rglob("*.pdf")) if kb_path.exists() else []
if kb_docs:
    st.info(f"Knowledge base: {len(kb_docs)} documents ready for RAG search (past proposals, boilerplate, pricing, compliance)")
else:
    st.warning("Knowledge base is empty. Add documents to data/knowledge_base/ for RAG retrieval.")


# ─── STEP 3: Run Agent ────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Step 3 — Run Analysis</div>', unsafe_allow_html=True)

ready = bool(st.session_state.rfp_text and st.session_state.openai_key)

if not ready:
    missing = []
    if not st.session_state.rfp_text:
        missing.append("Upload or select an RFP document")
    if not st.session_state.openai_key:
        missing.append("Enter your OpenAI API key in the sidebar")
    st.warning("To proceed: " + " | ".join(missing))

col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    run_btn = st.button(
        "🚀 Run RFP Analysis Agent",
        disabled=not ready or st.session_state.run_stage == "running",
        type="primary",
        use_container_width=True,
    )
with col2:
    reset_btn = st.button("🔄 Reset", use_container_width=True)
with col3:
    force_reingest = st.checkbox("Re-ingest KB", help="Force re-ingest knowledge base into ChromaDB")

if reset_btn:
    for key in ["graph", "checkpointer", "thread_id", "graph_state", "run_stage",
                "agent_log", "rfp_text", "rfp_filename", "error_message", "reviewer_comments"]:
        st.session_state[key] = None if key not in ("run_stage",) else "setup"
    st.session_state.run_stage = "setup"
    st.session_state.agent_log = []
    st.rerun()

# ─── Run the agent graph ──────────────────────────────────────────────────────
if run_btn and ready:
    st.session_state.run_stage = "running"
    st.session_state.agent_log = []
    st.session_state.thread_id = str(uuid.uuid4())[:8]

    progress_placeholder = st.empty()
    log_placeholder = st.empty()

    with st.spinner("Building agent graph and running analysis..."):
        try:
            # Build graph
            with progress_placeholder.container():
                st.markdown("**Building agent graph...**")
                render_progress("intake_agent")

            from graph.graph import build_graph, run_graph
            graph, checkpointer = build_graph(
                openai_api_key=st.session_state.openai_key,
                tavily_api_key=st.session_state.tavily_key,
                model=model,
                force_reingest=force_reingest,
                enable_checkpointing=True,
            )
            st.session_state.graph = graph
            st.session_state.checkpointer = checkpointer

            # Run graph (will pause at reviewer_node due to interrupt_before)
            result = run_graph(
                graph=graph,
                rfp_text=st.session_state.rfp_text,
                org_name=st.session_state.org_name,
                org_capabilities=st.session_state.org_capabilities,
                user_notes=st.session_state.user_notes,
                thread_id=st.session_state.thread_id,
            )

            st.session_state.graph_state = result
            st.session_state.run_stage = "awaiting_review"

        except Exception as e:
            st.session_state.run_stage = "error"
            st.session_state.error_message = str(e)

    st.rerun()


# ─── Display results: awaiting review ─────────────────────────────────────────
if st.session_state.run_stage == "awaiting_review":
    state = st.session_state.graph_state or {}

    render_progress("reviewer_node")

    st.success("All agents complete. Review the analysis below and approve or request revisions.")

    # ── Compliance scorecard ──────────────────────────────────────────────────
    st.markdown('<div class="section-header">Compliance Scorecard</div>', unsafe_allow_html=True)

    go_no_go = state.get("go_no_go_recommendation", "unknown")
    compliance_score = state.get("compliance_score", 0)
    compliance_summary = state.get("compliance_summary", "")

    status_class = {"go": "status-go", "no-go": "status-no-go"}.get(go_no_go, "status-conditional")
    status_label = {"go": "✅ GO", "no-go": "❌ NO-GO", "conditional-go": "⚠️ CONDITIONAL GO"}.get(go_no_go, go_no_go.upper())

    col1, col2 = st.columns([1, 3])
    with col1:
        st.markdown(f'<div class="status-card {status_class}"><h2>{status_label}</h2>'
                    f'<p>Compliance: {compliance_score:.0%}</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(compliance_summary)

    compliance_items = state.get("compliance_items", [])
    if compliance_items:
        with st.expander(f"View all {len(compliance_items)} compliance checks"):
            status_icons = {"met": "✅", "gap": "❌", "risk": "⚠️", "unknown": "❓"}
            for item in compliance_items:
                icon = status_icons.get(item.get("status", "unknown"), "❓")
                st.markdown(f"{icon} **{item.get('requirement', 'Requirement')}**")
                st.markdown(f"   - Evidence: {item.get('evidence', 'N/A')}")
                st.markdown(f"   - Action: *{item.get('recommendation', 'N/A')}*")

    # ── Agency background ─────────────────────────────────────────────────────
    with st.expander("Agency & Program Background (from web research)"):
        st.markdown(state.get("agency_background", "Not available."))
        web_results = state.get("web_results", [])
        if web_results:
            st.markdown(f"**Sources ({len(web_results)}):**")
            for r in web_results[:5]:
                st.markdown(f"- [{r.get('title', 'Source')}]({r.get('url', '#')})")

    # ── Win themes ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Strategic Win Themes</div>', unsafe_allow_html=True)
    win_themes = state.get("win_themes", [])
    for i, theme in enumerate(win_themes, 1):
        st.markdown(f"**{i}.** {theme}")

    # ── AI Scoring ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">AI Proposal Readiness Score</div>', unsafe_allow_html=True)
    scoring = state.get("scoring_results", {})
    if scoring:
        overall = scoring.get("overall_assessment", {})
        fit_score = overall.get("overall_fit_score", 0)
        probability = overall.get("funding_probability", "Unknown")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Fit Score", f"{fit_score}/100")
        with col2:
            st.metric("Funding Probability", probability)
        with col3:
            st.metric("Competitive Position", overall.get("competitive_position", "Unknown"))

        improvements = overall.get("top_3_improvements", [])
        if improvements:
            st.markdown("**Top Improvements Needed:**")
            for imp in improvements:
                st.markdown(f"{imp.get('priority', '?')}. **{imp.get('action', '')}** "
                            f"— Impact: {imp.get('impact', 'TBD')} | Effort: {imp.get('effort', 'TBD')}")

        section_scores = scoring.get("section_scores", [])
        if section_scores:
            with st.expander("Section-by-Section Scores"):
                for s in section_scores:
                    score = s.get("raw_score", 0)
                    color = "score-high" if score >= 75 else "score-medium" if score >= 55 else "score-low"
                    st.markdown(f"**{s.get('criterion', 'Criterion')}**: {score}/100")
                    st.markdown(
                        f'<div class="score-bar"><div class="score-fill {color}" style="width:{score}%"></div></div>',
                        unsafe_allow_html=True
                    )
                    if s.get("weaknesses"):
                        st.markdown("*Weaknesses: " + "; ".join(s["weaknesses"][:2]) + "*")

    # ── Response outline ──────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Response Outline</div>', unsafe_allow_html=True)
    outline = state.get("response_outline", [])
    if outline:
        for section in outline:
            with st.expander(f"**{section.get('section_number', '?')}. {section.get('title', 'Section')}** — {section.get('page_allocation', '?')} pages"):
                st.markdown("**Key Points to Address:**")
                for point in section.get("key_points", []):
                    st.markdown(f"- {point}")
                if section.get("reused_content"):
                    st.markdown("**Reusable Content Available:**")
                    for rc in section.get("reused_content", []):
                        st.markdown(f"- 📄 {rc}")

    # ── Draft executive summary ───────────────────────────────────────────────
    st.markdown('<div class="section-header">Draft Executive Summary</div>', unsafe_allow_html=True)
    exec_summary = state.get("draft_executive_summary", "")
    if exec_summary:
        st.markdown(exec_summary)

    # ── RAG sources ───────────────────────────────────────────────────────────
    rag_results = state.get("rag_results", [])
    if rag_results:
        with st.expander(f"Internal Knowledge Base: {len(rag_results)} relevant chunks found"):
            st.markdown(state.get("rag_summary", ""))

    # ─── HUMAN REVIEW GATE ────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-header">👤 Human Review Gate</div>', unsafe_allow_html=True)
    st.info("Review the analysis above. Approve to generate the final report, or request revisions.")

    reviewer_comments = st.text_area(
        "Reviewer Notes (optional)",
        placeholder="Enter any feedback, corrections, or instructions for the drafting agent...",
        height=100,
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Approve — Generate Final Report", type="primary", use_container_width=True):
            st.session_state.reviewer_comments = reviewer_comments
            _resume_after_review("approved", reviewer_comments)

    with col2:
        if st.button("🔄 Request Revisions — Re-run Drafting", use_container_width=True):
            st.session_state.reviewer_comments = reviewer_comments
            _resume_after_review("revision_requested", reviewer_comments)


def _resume_after_review(decision: str, comments: str):
    """Resume the LangGraph after human review decision."""
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    graph = st.session_state.graph

    try:
        # Update state with reviewer decision
        graph.update_state(
            config=config,
            values={
                "review_status": decision,
                "reviewer_comments": comments,
                "revision_instructions": comments if decision == "revision_requested" else "",
            },
        )

        # Resume graph execution
        with st.spinner("Generating final report..."):
            result = graph.invoke(None, config=config)
            st.session_state.graph_state = result
            st.session_state.run_stage = "revision_requested" if decision == "revision_requested" else "complete"

        st.rerun()

    except Exception as e:
        st.session_state.run_stage = "error"
        st.session_state.error_message = str(e)
        st.rerun()


# ─── Complete: show final report ──────────────────────────────────────────────
if st.session_state.run_stage == "complete":
    state = st.session_state.graph_state or {}

    render_progress("output_agent")

    st.success("Final RFP Response Brief generated!")

    tab1, tab2, tab3 = st.tabs(["📄 Final Report", "🔗 Citations", "📊 LangSmith Traces"])

    with tab1:
        final_md = state.get("final_report_md", "Report not generated.")
        st.markdown(final_md)

        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "Download Markdown Report",
                data=final_md,
                file_name=f"rfp_brief_{st.session_state.thread_id}.md",
                mime="text/markdown",
            )
        with col2:
            final_html = state.get("final_report_html", "")
            if final_html:
                st.download_button(
                    "Download HTML Report",
                    data=final_html,
                    file_name=f"rfp_brief_{st.session_state.thread_id}.html",
                    mime="text/html",
                )

    with tab2:
        citations = state.get("all_citations", [])
        if citations:
            st.markdown(f"**{len(citations)} sources referenced in this report:**")
            for c in citations:
                col1, col2 = st.columns([1, 4])
                with col1:
                    badge = "🔵 Internal" if c["type"] == "internal" else "🌐 Web"
                    st.markdown(f"{badge} [{c['id']}]")
                with col2:
                    if c.get("url"):
                        st.markdown(f"[{c['source']}]({c['url']})")
                    else:
                        st.markdown(f"{c['source']} — {c.get('category', 'N/A')}")
        else:
            st.info("No citations recorded.")

    with tab3:
        if st.session_state.langsmith_key:
            st.success("LangSmith tracing was active during this run.")
            st.markdown(
                "View traces at: [smith.langchain.com](https://smith.langchain.com) "
                f"→ Project: **rfp-response-agent** → Thread: **{st.session_state.thread_id}**"
            )
        else:
            st.info("LangSmith tracing was not enabled for this run. "
                    "Add LANGSMITH_API_KEY in the sidebar to enable full observability.")
        st.markdown("""
**What LangSmith shows for this agent:**
- Full token usage per node
- Latency breakdown by agent step
- Input/output for every LLM call
- RAG retrieval scores
- State transitions at each graph node
- Human interrupt and resume event
        """)

    if st.button("Start New Analysis"):
        for key in ["graph_state", "run_stage", "rfp_text", "rfp_filename"]:
            st.session_state[key] = None if key != "run_stage" else "setup"
        st.session_state.run_stage = "setup"
        st.rerun()


# ─── Error state ──────────────────────────────────────────────────────────────
if st.session_state.run_stage == "error":
    st.error("An error occurred during analysis:")
    st.code(st.session_state.error_message, language="text")

    if "OPENAI_API_KEY" in (st.session_state.error_message or ""):
        st.warning("OpenAI API key issue — check your key in the sidebar.")
    elif "chroma" in (st.session_state.error_message or "").lower():
        st.warning("ChromaDB issue — try checking the data/chroma_db directory or use 'Re-ingest KB'.")

    if st.button("Reset and Try Again"):
        st.session_state.run_stage = "setup"
        st.session_state.error_message = ""
        st.rerun()
