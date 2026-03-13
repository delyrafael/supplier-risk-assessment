"""
app.py — Streamlit Dashboard
-----------------------------
Pages:
  1. 🗺  World Risk Map      — Plotly globe with supplier markers (color = risk level)
  2. 📋  Supplier Details    — Click any supplier to see contributing news & NLP results
  3. 🔬  What-If Simulator   — Type any headline and watch risk scores update live

Run locally:
    streamlit run app.py

Deploy free to Streamlit Community Cloud:
    https://share.streamlit.io  (connect GitHub repo, set app.py as entry point)
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import time
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Supplier Risk Intelligence",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .risk-badge-critical { background:#e63946; color:white; padding:3px 10px; border-radius:12px; font-weight:bold; }
    .risk-badge-high     { background:#f4a261; color:white; padding:3px 10px; border-radius:12px; font-weight:bold; }
    .risk-badge-medium   { background:#e9c46a; color:#333;  padding:3px 10px; border-radius:12px; font-weight:bold; }
    .risk-badge-low      { background:#2a9d8f; color:white; padding:3px 10px; border-radius:12px; font-weight:bold; }
    .metric-card { background:#1e1e2e; border-radius:10px; padding:16px; margin:4px; }
    .stTabs [data-baseweb="tab"] { font-size:16px; font-weight:600; }
</style>
""", unsafe_allow_html=True)


# ── Data loaders ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)  # refresh every 5 minutes
def load_supplier_scores() -> pd.DataFrame:
    scores_path = Path("data/latest_scores.csv")
    suppliers_path = Path("data/suppliers.csv")

    if scores_path.exists():
        return pd.read_csv(scores_path)

    # Fallback: use supplier baseline if pipeline hasn't run yet
    df = pd.read_csv(suppliers_path)
    df["risk_score"] = df["risk_baseline"]
    df["risk_level"] = df["risk_baseline"].apply(score_to_level)
    df["risk_color"] = df["risk_baseline"].apply(score_to_color)
    df["contributing_news_count"] = 0
    return df


@st.cache_data(ttl=300)
def load_nlp_results() -> pd.DataFrame:
    path = Path("data/nlp_results.csv")
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data(ttl=300)
def load_news() -> pd.DataFrame:
    path = Path("data/mock_news.csv")
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def score_to_level(score: float) -> str:
    if score >= 76: return "CRITICAL"
    if score >= 51: return "HIGH"
    if score >= 26: return "MEDIUM"
    return "LOW"


def score_to_color(score: float) -> str:
    return {"CRITICAL": "#e63946", "HIGH": "#f4a261", "MEDIUM": "#e9c46a", "LOW": "#2a9d8f"}[
        score_to_level(score)
    ]


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/supply-chain.png", width=64)
    st.title("Supplier Risk Intelligence")
    st.caption("Powered by FinBERT + Zero-Shot NLP")
    st.divider()

    run_pipeline = st.button("🔄 Refresh Pipeline", use_container_width=True, type="primary")
    use_mock = st.toggle("Use Mock Data (offline)", value=True)

    if run_pipeline:
        with st.spinner("Running pipeline..."):
            import subprocess, sys
            mode = "--mock" if use_mock else "--live"
            result = subprocess.run(
                [sys.executable, "main.py", mode],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                st.success("Pipeline complete!")
                st.cache_data.clear()
                st.rerun()
            else:
                st.error(f"Pipeline error:\n{result.stderr[-500:]}")

    st.divider()
    alert_threshold = st.slider("Alert Threshold", 0, 100, 70)
    st.caption("Suppliers above this score trigger alerts.")

    st.divider()
    st.markdown("**Data Sources**")
    st.markdown("- 📡 GDELT Project (free)")
    st.markdown("- 📰 NewsAPI (free tier)")
    st.markdown("- 🧪 Mock CSV (demo)")
    st.markdown("**NLP Models**")
    st.markdown("- 🤗 FinBERT (ProsusAI)")
    st.markdown("- 🤗 BART-MNLI (Zero-shot)")
    st.markdown("- 🔵 spaCy en_core_web_sm")


# ── Load data ─────────────────────────────────────────────────────────────────
df = load_supplier_scores()
nlp_df = load_nlp_results()
news_df = load_news()

# ── Top KPI strip ──────────────────────────────────────────────────────────────
st.title("🌐 Global Supplier Risk Dashboard")
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Total Suppliers", len(df))
with col2:
    critical = len(df[df["risk_level"] == "CRITICAL"])
    st.metric("🔴 Critical", critical, delta=f"+{critical}" if critical else None,
              delta_color="inverse")
with col3:
    high = len(df[df["risk_level"] == "HIGH"])
    st.metric("🟠 High", high)
with col4:
    avg_score = df["risk_score"].mean()
    st.metric("Avg Risk Score", f"{avg_score:.1f}/100")
with col5:
    alerts = len(df[df["risk_score"] >= alert_threshold])
    st.metric(f"🚨 Alerts >{alert_threshold}", alerts)

st.divider()

# ── Main tabs ─────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🗺  World Risk Map", "📋  Supplier Details", "🔬  What-If Simulator"])


# ═══════════════════════════════════════════════════════════
# TAB 1: World Risk Map
# ═══════════════════════════════════════════════════════════
with tab1:
    st.subheader("Global Supplier Risk Map")
    st.caption("Bubble size = annual contract value. Color = current risk level.")

    fig = px.scatter_geo(
        df,
        lat="lat",
        lon="lon",
        color="risk_level",
        size="annual_value_usd",
        hover_name="name",
        hover_data={
            "country": True,
            "risk_score": ":.1f",
            "risk_level": True,
            "product_category": True,
            "shipping_route": True,
            "lat": False,
            "lon": False,
            "annual_value_usd": ":,.0f"
        },
        color_discrete_map={
            "CRITICAL": "#e63946",
            "HIGH":     "#f4a261",
            "MEDIUM":   "#e9c46a",
            "LOW":      "#2a9d8f"
        },
        category_orders={"risk_level": ["CRITICAL", "HIGH", "MEDIUM", "LOW"]},
        size_max=40,
        projection="natural earth",
        title=""
    )
    fig.update_layout(
        geo=dict(
            showframe=False,
            showcoastlines=True,
            coastlinecolor="#444",
            showland=True,
            landcolor="#1e1e2e",
            showocean=True,
            oceancolor="#0d1117",
            showlakes=False,
            showcountries=True,
            countrycolor="#333",
            bgcolor="#0d1117",
        ),
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font_color="white",
        legend=dict(
            bgcolor="#1e1e2e",
            font_color="white",
            title_font_color="white"
        ),
        height=520,
        margin=dict(l=0, r=0, t=10, b=0)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Score bar chart below map
    st.subheader("Risk Score Ranking")
    bar_df = df.sort_values("risk_score", ascending=True)
    fig_bar = go.Figure(go.Bar(
        x=bar_df["risk_score"],
        y=bar_df["name"],
        orientation="h",
        marker_color=bar_df["risk_color"],
        text=bar_df["risk_score"].apply(lambda s: f"{s:.1f}"),
        textposition="outside"
    ))
    fig_bar.update_layout(
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font_color="white",
        xaxis=dict(range=[0, 105], gridcolor="#333"),
        yaxis=dict(gridcolor="#333"),
        height=350,
        margin=dict(l=10, r=40, t=10, b=10)
    )
    fig_bar.add_vline(x=alert_threshold, line_dash="dash", line_color="#e63946",
                       annotation_text=f"Alert threshold ({alert_threshold})",
                       annotation_font_color="#e63946")
    st.plotly_chart(fig_bar, use_container_width=True)


# ═══════════════════════════════════════════════════════════
# TAB 2: Supplier Details
# ═══════════════════════════════════════════════════════════
with tab2:
    st.subheader("Supplier Risk Details")

    selected_name = st.selectbox(
        "Select a supplier to inspect:",
        options=df.sort_values("risk_score", ascending=False)["name"].tolist()
    )

    if selected_name:
        row = df[df["name"] == selected_name].iloc[0]
        sup_id = row["supplier_id"]
        level = row["risk_level"]
        badge_class = f"risk-badge-{level.lower()}"

        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            st.markdown(f"**Supplier:** {row['name']}")
            st.markdown(f"**Country:** 🌍 {row['country']}")
            st.markdown(f"**Category:** {row.get('product_category', 'N/A')}")
        with c2:
            st.markdown(f"**Shipping Route:** {row.get('shipping_route', 'N/A')}")
            st.markdown(
                f"**Annual Value:** ${float(row.get('annual_value_usd', 0)):,.0f}"
            )
        with c3:
            st.metric(
                label="Risk Score",
                value=f"{row['risk_score']:.1f} / 100",
                delta=row['risk_level']
            )
            st.markdown(
                f'<span class="{badge_class}">{level}</span>',
                unsafe_allow_html=True
            )

        st.divider()

        # Risk gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=row['risk_score'],
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Current Risk Score", 'font': {'color': 'white', 'size': 16}},
            number={'font': {'color': 'white', 'size': 48}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': 'white', 'tickfont': {'color': 'white'}},
                'bar': {'color': row['risk_color']},
                'bgcolor': '#1e1e2e',
                'bordercolor': '#333',
                'steps': [
                    {'range': [0, 25],  'color': '#1a3d35'},
                    {'range': [25, 50], 'color': '#3d3210'},
                    {'range': [50, 75], 'color': '#3d2205'},
                    {'range': [75, 100], 'color': '#3d0a0e'},
                ],
                'threshold': {
                    'line': {'color': '#ff6b6b', 'width': 3},
                    'thickness': 0.8,
                    'value': alert_threshold
                }
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor="#0d1117",
            font_color="white",
            height=250,
            margin=dict(l=30, r=30, t=30, b=10)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Contributing news
        st.subheader("📰 Recent Contributing News")
        if not nlp_df.empty:
            sup_news = nlp_df[
                nlp_df["matched_suppliers"].fillna("").str.contains(sup_id, na=False)
            ]
            if not sup_news.empty:
                for _, nrow in sup_news.iterrows():
                    sentiment_color = {
                        "negative": "🔴",
                        "neutral":  "🟡",
                        "positive": "🟢"
                    }.get(nrow.get("sentiment", "neutral"), "⚪")

                    with st.expander(
                        f"{sentiment_color} {nrow.get('title', 'Unknown title')[:90]}"
                    ):
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.markdown(f"**Risk Category:** `{nrow.get('risk_category', 'N/A')}`")
                            st.markdown(f"**Confidence:** {float(nrow.get('risk_confidence', 0)):.0%}")
                        with col_b:
                            st.markdown(f"**Sentiment:** {nrow.get('sentiment', 'N/A')} ({float(nrow.get('sentiment_score', 0)):.0%})")
                            st.markdown(f"**Locations NER:** {nrow.get('entities_loc', 'N/A')}")
            else:
                st.info("No news articles matched this supplier in the latest run.")
        else:
            st.info("Run the pipeline first to see contributing news analysis.")


# ═══════════════════════════════════════════════════════════
# TAB 3: What-If Simulator
# ═══════════════════════════════════════════════════════════
with tab3:
    st.subheader("🔬 Breaking News Simulator")
    st.markdown(
        "Type any custom headline below. The NLP pipeline will analyze it in real-time "
        "and show which suppliers are at risk — and by how much."
    )

    col_input, col_examples = st.columns([2, 1])

    with col_examples:
        st.markdown("**Try these examples:**")
        examples = [
            "Port of Bandar Abbas blocked by Iranian military",
            "Massive earthquake strikes Taiwan semiconductor zone",
            "Bangladesh garment workers declare indefinite strike",
            "Houthi missiles target Red Sea cargo vessels",
            "Shanghai port operations restored to full capacity",
        ]
        for ex in examples:
            if st.button(f"📌 {ex[:50]}...", key=f"ex_{ex[:20]}", use_container_width=True):
                st.session_state["sim_headline"] = ex

    with col_input:
        sim_headline = st.text_area(
            "Breaking news headline:",
            value=st.session_state.get("sim_headline", ""),
            height=100,
            placeholder="e.g. Port of Bandar Abbas is blocked due to military conflict..."
        )

        run_sim = st.button("⚡ Analyze Risk Impact", type="primary", use_container_width=True)

    if run_sim and sim_headline.strip():
        with st.spinner("Running NLP analysis..."):
            try:
                from pipeline.nlp_pipeline import NLPPipeline
                from pipeline.risk_scoring import RiskScoringEngine

                nlp = NLPPipeline()
                result = nlp.process_article("SIM_001", sim_headline, sim_headline)
                nlp_sim_df = nlp.results_to_dataframe([result])

                engine = RiskScoringEngine(suppliers_path="data/suppliers.csv")
                engine.update_supplier_scores(nlp_sim_df)
                sim_summary = engine.get_summary_df()
                baseline_df = pd.read_csv("data/suppliers.csv").set_index("supplier_id")

                st.divider()
                st.subheader("📊 Simulation Results")

                # NLP interpretation cards
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.info(f"**Risk Category**\n\n{result.risk_category}\n\n({result.risk_confidence:.0%} confidence)")
                with c2:
                    sentiment_emoji = {"negative": "🔴", "neutral": "🟡", "positive": "🟢"}.get(result.sentiment, "⚪")
                    st.info(f"**FinBERT Sentiment**\n\n{sentiment_emoji} {result.sentiment.capitalize()}\n\n({result.sentiment_score:.0%} confidence)")
                with c3:
                    locs = result.entities_loc or ["None detected"]
                    matched = result.matched_suppliers or ["None"]
                    st.info(f"**Locations Detected**\n\n{', '.join(locs)}\n\n**Matched Suppliers:** {', '.join(matched)}")

                # Show impact per supplier
                st.subheader("Supplier Impact Analysis")
                impact_rows = []
                for _, row in sim_summary.iterrows():
                    sid = row["supplier_id"]
                    baseline = float(baseline_df.loc[sid, "risk_baseline"])
                    delta = row["risk_score"] - baseline
                    impact_rows.append({
                        "Supplier": row["name"],
                        "Country": row["country"],
                        "Baseline": baseline,
                        "New Score": row["risk_score"],
                        "Delta": delta,
                        "Risk Level": row["risk_level"],
                    })

                impact_df = pd.DataFrame(impact_rows).sort_values("Delta", ascending=False)

                fig_impact = go.Figure()
                fig_impact.add_trace(go.Bar(
                    x=impact_df["Supplier"],
                    y=impact_df["Baseline"],
                    name="Baseline",
                    marker_color="#2a9d8f",
                ))
                fig_impact.add_trace(go.Bar(
                    x=impact_df["Supplier"],
                    y=impact_df["Delta"].clip(lower=0),
                    name="Impact Added",
                    marker_color="#e63946",
                ))
                fig_impact.update_layout(
                    barmode="stack",
                    paper_bgcolor="#0d1117",
                    plot_bgcolor="#0d1117",
                    font_color="white",
                    xaxis=dict(gridcolor="#333", tickangle=-20),
                    yaxis=dict(range=[0, 105], gridcolor="#333", title="Risk Score"),
                    legend=dict(bgcolor="#1e1e2e"),
                    height=380,
                    margin=dict(l=10, r=10, t=10, b=10)
                )
                fig_impact.add_hline(
                    y=alert_threshold, line_dash="dash", line_color="#e63946",
                    annotation_text=f"Alert threshold ({alert_threshold})",
                    annotation_font_color="#e63946"
                )
                st.plotly_chart(fig_impact, use_container_width=True)

                # Show affected suppliers only
                affected = impact_df[impact_df["Delta"] > 0.5]
                if not affected.empty:
                    st.warning(f"⚠️ {len(affected)} supplier(s) affected by this headline:")
                    st.dataframe(
                        affected[["Supplier", "Country", "Baseline", "New Score", "Delta", "Risk Level"]]
                        .style.background_gradient(subset=["Delta"], cmap="Reds"),
                        use_container_width=True
                    )
                else:
                    st.success("✅ No significant supplier impact detected for this headline.")

            except ImportError as e:
                st.error(
                    f"Pipeline modules not available: {e}\n\n"
                    "Make sure all dependencies are installed:\n"
                    "`pip install -r requirements.txt`\n\n"
                    "And spaCy model:\n"
                    "`python -m spacy download en_core_web_sm`"
                )
            except Exception as e:
                st.error(f"Simulation error: {str(e)}")

    elif run_sim:
        st.warning("Please enter a headline first.")
