import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import os

from utils.document_loader import load_document, split_document
from utils.rag_pipeline import create_vector_store, retrieve_relevant_chunks
from utils.claude_api import generate_response, extract_dashboard_data

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RetailPulse AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #060d1f; }

    [data-testid="stSidebar"] {
        background-color: #040b1a;
        border-right: 1px solid #1e3a5f;
    }

    .section-header {
        font-size: 11px;
        font-weight: 600;
        color: #6b8cba;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 1.5rem 0 0.75rem;
    }

    .metric-card-0 {
        background: linear-gradient(135deg, #0d1a33, #1a1040);
        border: 1px solid #4d3fa0;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-card-1 {
        background: linear-gradient(135deg, #0d2420, #0a2818);
        border: 1px solid #1d7a5a;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-card-2 {
        background: linear-gradient(135deg, #1a1008, #251808);
        border: 1px solid #b07020;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-card-3 {
        background: linear-gradient(135deg, #1a0810, #250818);
        border: 1px solid #b02060;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }

    .metric-value-0 { font-size: 28px; font-weight: 700; color: #7b6ef5; line-height: 1.2; }
    .metric-value-1 { font-size: 28px; font-weight: 700; color: #34d4a0; line-height: 1.2; }
    .metric-value-2 { font-size: 28px; font-weight: 700; color: #f5a623; line-height: 1.2; }
    .metric-value-3 { font-size: 28px; font-weight: 700; color: #f56ba0; line-height: 1.2; }

    .metric-unit { font-size: 16px; opacity: 0.8; }
    .metric-label {
        font-size: 11px;
        color: #6b8cba;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-top: 4px;
    }

    .insight-pill {
        background: #0d1a33;
        border-left: 3px solid #7b6ef5;
        border-radius: 0 8px 8px 0;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 13px;
        color: #a8bdd8;
        line-height: 1.5;
    }

    .company-tag {
        display: inline-block;
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 12px;
        margin: 3px;
        font-weight: 500;
    }
    .company-tag-0 { background: #1a1040; border: 1px solid #4d3fa0; color: #9b8ef5; }
    .company-tag-1 { background: #0d2420; border: 1px solid #1d7a5a; color: #34d4a0; }
    .company-tag-2 { background: #1a1008; border: 1px solid #b07020; color: #f5a623; }
    .company-tag-3 { background: #1a0810; border: 1px solid #b02060; color: #f56ba0; }
    .company-tag-4 { background: #081a1a; border: 1px solid #207070; color: #34d4d4; }

    .source-label {
        font-size: 11px;
        color: #6b8cba;
        padding: 4px 10px;
        background: #0d1a33;
        border-radius: 999px;
        display: inline-block;
        border: 1px solid #1e3a5f;
    }

    .section-title {
        font-size: 13px;
        font-weight: 600;
        color: #6b8cba;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-bottom: 12px;
        margin-top: 4px;
    }

    .empty-state {
        text-align: center;
        padding: 5rem 2rem;
        color: #6b8cba;
    }
    .empty-state h3 {
        font-size: 18px;
        font-weight: 500;
        color: #a8bdd8;
        margin: 1rem 0 0.5rem;
    }
    .empty-state p { font-size: 14px; line-height: 1.6; }

    .stButton button {
        background: linear-gradient(135deg, #1a4fd6, #7b3fa0);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 500;
        width: 100%;
    }
    .stButton button:hover {
        background: linear-gradient(135deg, #2560f5, #9b4fc0);
    }

    hr { border-color: #1e3a5f; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Colour palettes ───────────────────────────────────────────────────────────
BAR_COLORS = ["#7b6ef5", "#34d4a0", "#f5a623", "#f56ba0", "#34d4d4", "#f5d034"]
PIE_COLORS = ["#7b6ef5", "#34d4a0", "#f5a623", "#f56ba0", "#34d4d4", "#f5d034"]
METRIC_COLORS = ["#7b6ef5", "#34d4a0", "#f5a623", "#f56ba0"]

CHART_LAYOUT = dict(
    plot_bgcolor="#0d1a33",
    paper_bgcolor="#0d1a33",
    font_color="#a8bdd8",
    title_font_color="#e8edf5",
    title_font_size=13,
    margin=dict(t=40, b=20, l=20, r=20),
    showlegend=True,
    legend=dict(font=dict(color="#a8bdd8"), bgcolor="#0d1a33")
)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in {
    "vector_store": None,
    "all_chunks": None,
    "chat_history": [],
    "doc_processed": False,
    "analysis_result": None,
    "dashboard_data": None,
    "last_uploaded": None,
    "doc_name": None
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 RetailPulse AI")
    st.markdown("<p style='color:#6b8cba;font-size:13px;margin-top:-8px'>Business intelligence, powered by AI</p>", unsafe_allow_html=True)
    st.divider()

    st.markdown("<div class='section-header'>Upload Report</div>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("PDF or DOCX", type=["pdf", "docx"], label_visibility="collapsed")

    if uploaded_file is not None and uploaded_file.name != st.session_state.last_uploaded:
        with st.spinner("Processing document..."):
            with open(uploaded_file.name, "wb") as f:
                f.write(uploaded_file.getbuffer())
            documents = load_document(uploaded_file.name)
            chunks = split_document(documents)
            st.session_state.vector_store = create_vector_store(chunks)
            st.session_state.all_chunks = chunks
            st.session_state.doc_processed = True
            st.session_state.chat_history = []
            st.session_state.analysis_result = None
            st.session_state.last_uploaded = uploaded_file.name
            st.session_state.doc_name = uploaded_file.name

        with st.spinner("Building dashboard..."):
            st.session_state.dashboard_data = extract_dashboard_data(st.session_state.all_chunks)

    if st.session_state.doc_processed:
        st.success("✓ Document ready")

    st.divider()
    st.markdown("<div class='section-header'>Analysis Mode</div>", unsafe_allow_html=True)
    mode = st.selectbox("Mode", ["Executive Summary", "Competitor Analysis", "Risk Assessment"], label_visibility="collapsed")

    if st.session_state.doc_processed:
        if st.button("Run Analysis"):
            mode_prompts = {
                "Executive Summary": "Give a comprehensive executive summary of this report. Cover key insights, performance highlights, main findings, and strategic recommendations. Use headers and bullet points. Be specific and use data from the document.",
                "Competitor Analysis": "Analyse all competitor information in this document. Use clear headers. Identify competitor strengths, weaknesses, market positioning, threats, and opportunities. Include a summary table if possible.",
                "Risk Assessment": "Identify all business risks, market risks, and operational risks in this document. Use clear headers and a structured format. For each risk explain the impact and suggest a mitigation strategy."
            }
            with st.spinner("Analysing document..."):
                chunks = retrieve_relevant_chunks(st.session_state.vector_store, mode_prompts[mode])
                result = generate_response(mode_prompts[mode], chunks)
                st.session_state.analysis_result = {"mode": mode, "text": result}

    st.divider()
    st.markdown("<p style='color:#6b8cba;font-size:12px;line-height:1.6'>Upload any business report — retail, FMCG, legal tech, or market intelligence — to extract AI-powered insights instantly.</p>", unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("# RetailPulse AI")
st.markdown("<p style='color:#6b8cba;margin-top:-12px;margin-bottom:1.5rem'>Upload any business report and get instant AI-powered insights, competitor intelligence, and strategic recommendations.</p>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🧠 AI Analysis", "💬 Chat"])


# ── TAB 1: Dashboard ──────────────────────────────────────────────────────────
with tab1:
    if not st.session_state.doc_processed or st.session_state.dashboard_data is None:
        st.markdown("""
        <div class='empty-state'>
            <p style='font-size:52px'>📊</p>
            <h3>Upload a document to generate your dashboard</h3>
            <p>RetailPulse AI will automatically extract key metrics,<br>
            build charts, and surface top insights from your report.</p>
            <br>
            <p style='font-size:12px;color:#4a6a9a'>Works with retail reports · FMCG market data · Legal tech reports · Competitor intelligence</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        data = st.session_state.dashboard_data

        col_title, col_source = st.columns([3, 1])
        with col_title:
            st.markdown(f"### {data.get('title', 'Document Dashboard')}")
        with col_source:
            if st.session_state.doc_name:
                st.markdown(f"<div class='source-label'>📄 {st.session_state.doc_name[:35]}</div>", unsafe_allow_html=True)

        st.divider()

        # Metric cards — each a different colour
        metrics = data.get("metrics", [])
        if metrics:
            st.markdown("<div class='section-title'>Key Metrics</div>", unsafe_allow_html=True)
            cols = st.columns(len(metrics[:4]))
            for i, metric in enumerate(metrics[:4]):
                with cols[i]:
                    st.markdown(f"""
                    <div class='metric-card-{i}'>
                        <div class='metric-value-{i}'>{metric.get('value', 'N/A')}<span class='metric-unit'>{metric.get('unit', '')}</span></div>
                        <div class='metric-label'>{metric.get('label', '')}</div>
                    </div>
                    """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Charts — multi-colour
        chart_bar = data.get("chart_bar", {})
        chart_pie = data.get("chart_pie", {})

        if chart_bar and chart_pie:
            col1, col2 = st.columns(2)

            with col1:
                try:
                    fig_bar = go.Figure(data=[
                        go.Bar(
                            x=chart_bar.get("labels", []),
                            y=chart_bar.get("values", []),
                            marker_color=BAR_COLORS[:len(chart_bar.get("labels", []))],
                            marker_line_color="rgba(0,0,0,0)",
                        )
                    ])
                    fig_bar.update_layout(
                        title=chart_bar.get("title", ""),
                        xaxis_title="",
                        yaxis_title="",
                        **CHART_LAYOUT
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)
                except Exception:
                    st.info("Chart data unavailable for this document")

            with col2:
                try:
                    fig_pie = go.Figure(data=[
                        go.Pie(
                            labels=chart_pie.get("labels", []),
                            values=chart_pie.get("values", []),
                            marker_colors=PIE_COLORS[:len(chart_pie.get("labels", []))],
                            hole=0.4,
                            textfont=dict(color="#e8edf5", size=12),
                        )
                    ])
                    fig_pie.update_layout(
                        title=chart_pie.get("title", ""),
                        **CHART_LAYOUT
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                except Exception:
                    st.info("Chart data unavailable for this document")

        st.divider()

        # Bottom row
        col3, col4 = st.columns([3, 2])

        with col3:
            insights = data.get("top_insights", [])
            if insights:
                st.markdown("<div class='section-title'>Top Insights</div>", unsafe_allow_html=True)
                for insight in insights:
                    st.markdown(f"<div class='insight-pill'>{insight}</div>", unsafe_allow_html=True)

        with col4:
            companies = data.get("key_companies", [])
            if companies:
                st.markdown("<div class='section-title'>Key Companies & Brands</div>", unsafe_allow_html=True)
                tags_html = "".join([
                    f"<span class='company-tag company-tag-{i % 5}'>{c}</span>"
                    for i, c in enumerate(companies)
                ])
                st.markdown(tags_html, unsafe_allow_html=True)


# ── TAB 2: AI Analysis ────────────────────────────────────────────────────────
with tab2:
    if not st.session_state.doc_processed:
        st.markdown("""
        <div class='empty-state'>
            <p style='font-size:52px'>📄</p>
            <h3>Upload a document to get started</h3>
            <p>Upload any PDF or DOCX report from the sidebar.<br>
            Then select an analysis mode and click <strong style='color:#a8bdd8'>Run Analysis</strong>.</p>
        </div>
        """, unsafe_allow_html=True)
    elif st.session_state.analysis_result is None:
        st.markdown("""
        <div class='empty-state'>
            <p style='font-size:52px'>🧠</p>
            <h3>Document ready — run your analysis</h3>
            <p>Choose <strong style='color:#a8bdd8'>Executive Summary</strong>, <strong style='color:#a8bdd8'>Competitor Analysis</strong>, or <strong style='color:#a8bdd8'>Risk Assessment</strong><br>
            from the sidebar, then click Run Analysis.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        result = st.session_state.analysis_result
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"### {result['mode']}")
        with col2:
            if st.session_state.doc_name:
                st.markdown(f"<div class='source-label'>📄 {st.session_state.doc_name[:35]}</div>", unsafe_allow_html=True)
        st.divider()
        st.markdown(result['text'])


# ── TAB 3: Chat ───────────────────────────────────────────────────────────────
with tab3:
    if not st.session_state.doc_processed:
        st.markdown("""
        <div class='empty-state'>
            <p style='font-size:52px'>💬</p>
            <h3>Upload a document to start chatting</h3>
            <p>Ask any question about your uploaded report.<br>
            The AI answers based on the actual document content.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Ask anything about your document..."):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    chunks = retrieve_relevant_chunks(st.session_state.vector_store, prompt)
                    response = generate_response(prompt, chunks)
                st.markdown(response)
                st.session_state.chat_history.append({"role": "assistant", "content": response})