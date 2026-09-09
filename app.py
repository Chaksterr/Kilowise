# app.py
# Streamlit dashboard for the RTE Load Forecasting project.
# Run: uv run streamlit run app.py

import json
import pathlib
import warnings
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import mlflow

warnings.filterwarnings("ignore")

PROJECT_ROOT   = pathlib.Path(__file__).resolve().parent
MLFLOW_URI     = f"sqlite:///{PROJECT_ROOT}/mlflow.db"
FEATURES_PATH  = PROJECT_ROOT / "data" / "processed" / "features.parquet"
REPORT_PATH    = PROJECT_ROOT / "reports" / "monitoring" / "drift_report.html"
SUMMARY_PATH   = PROJECT_ROOT / "reports" / "monitoring" / "drift_summary.json"

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RTE Load Forecasting",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0f172a;
    color: #e2e8f0;
}
.block-container { padding: 3rem 2.5rem 3rem; max-width: 1400px; }

/* Custom nav bar */
.nav-bar {
    display: flex;
    gap: 0.4rem;
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 0.4rem;
    margin-bottom: 2rem;
}
/* Override Streamlit button styling inside the nav */
[data-testid="stHorizontalBlock"] [data-testid="stButton"] button {
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    border: none !important;
    transition: all 0.15s ease !important;
    width: 100%;
    text-align: center;
}

/* KPI cards */
.kpi-card {
    background: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
}
.kpi-value { font-size: 1.85rem; font-weight: 700; color: #f1f5f9; line-height: 1.2; }
.kpi-label { font-size: 0.72rem; font-weight: 600; color: #64748b; text-transform: uppercase; letter-spacing: 0.09em; margin-top: 0.35rem; }
.kpi-sub   { font-size: 0.78rem; color: #475569; margin-top: 0.2rem; }

/* Hero header */
.hero {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid #475569;
    border-radius: 16px;
    padding: 2.2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5), 0 8px 10px -6px rgba(0, 0, 0, 0.3);
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 250px; height: 250px;
    background: radial-gradient(circle, rgba(59,130,246,0.18) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-badge {
    display: inline-block;
    background: rgba(59,130,246,0.2);
    border: 1px solid rgba(59,130,246,0.4);
    color: #93c5fd;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 0.25rem 0.8rem;
    border-radius: 20px;
    margin-bottom: 0.75rem;
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.2;
    margin: 0 0 0.5rem;
}
.hero-sub {
    font-size: 0.95rem;
    color: #cbd5e1;
    line-height: 1.7;
}
.hero-meta {
    display: flex;
    gap: 2rem;
    margin-top: 1.2rem;
    flex-wrap: wrap;
    padding-top: 1rem;
    border-top: 1px solid #1e293b;
}
/* Refresh button container styling inside hero */
.hero-action {
    position: absolute;
    top: 2rem;
    right: 2.5rem;
}
/* Refresh button overrides */
[data-testid="stButton"] button {
    background: #1e293b !important;
    color: #94a3b8 !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    font-family: 'Inter', sans-serif !important;
    transition: all 0.15s !important;
    padding: 0.4rem 1rem !important;
    min-height: auto !important;
}
[data-testid="stButton"] button:hover {
    background: #334155 !important;
    color: #f1f5f9 !important;
    border-color: #475569 !important;
}
.hero-meta-item {
    font-size: 0.85rem;
    color: #94a3b8;
}
.hero-meta-item b {
    display: block;
    color: #cbd5e1;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.15rem;
}

/* Champion banner */
.champion-card {
    background: linear-gradient(135deg, #064e3b 0%, #0f172a 100%);
    border: 1px solid #065f46;
    border-radius: 14px;
    padding: 1.2rem 1.6rem;
    margin-bottom: 1.5rem;
}
.champion-label { font-size: 0.7rem; font-weight: 700; color: #6ee7b7; text-transform: uppercase; letter-spacing: 0.1em; }
.champion-name  { font-size: 1.5rem; font-weight: 700; color: #34d399; margin: 0.25rem 0; }
.champion-stats { font-size: 0.85rem; color: #a7f3d0; }

/* Model rank card */
.model-row {
    display: flex;
    align-items: center;
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 0.8rem 1.1rem;
    margin-bottom: 0.5rem;
    gap: 1rem;
}
.model-rank  { font-size: 0.75rem; font-weight: 700; color: #64748b; width: 1.5rem; }
.model-name  { flex: 1; font-size: 0.9rem; font-weight: 500; color: #e2e8f0; }
.model-mape  { font-size: 1rem; font-weight: 700; color: #f1f5f9; text-align: right; }
.model-bar   { height: 6px; border-radius: 3px; margin-top: 3px; }

/* Section label */
.section-label {
    font-size: 0.72rem;
    font-weight: 700;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.75rem;
    margin-top: 1.25rem;
}

/* Page header */
.page-header { margin-bottom: 1.5rem; }
.page-title  { font-size: 1.5rem; font-weight: 700; color: #f1f5f9; margin: 0; }
.page-sub    { font-size: 0.85rem; color: #64748b; margin-top: 0.25rem; }
</style>
""", unsafe_allow_html=True)

# ── Data loaders ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def load_features():
    df = pd.read_parquet(FEATURES_PATH)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    return df.sort_values("datetime").reset_index(drop=True)


@st.cache_data(ttl=300)
def load_mlflow_runs():
    client = mlflow.tracking.MlflowClient(MLFLOW_URI)
    runs   = client.search_runs(["1"], order_by=["metrics.val_mape ASC"], max_results=10)
    rows   = []
    for run in runs:
        name = run.data.tags.get("mlflow.runName", run.info.run_id)
        rows.append({
            "Model":     name.replace("_", " ").title(),
            "MAE (MW)":  round(run.data.metrics.get("val_mae", 0), 1),
            "RMSE (MW)": round(run.data.metrics.get("val_rmse", 0), 1),
            "MAPE (%)":  round(run.data.metrics.get("val_mape", 0), 4),
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=300)
def load_drift_summary():
    if SUMMARY_PATH.exists():
        with open(SUMMARY_PATH) as f:
            return json.load(f)
    return None


CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#94a3b8", size=12),
    margin=dict(l=0, r=0, t=16, b=0),
    xaxis=dict(showgrid=False, color="#64748b"),
    yaxis=dict(gridcolor="#1e293b", color="#64748b"),
    showlegend=False,
)

# ── Header ────────────────────────────────────────────────────────────────────

# Resolve last-updated timestamp before rendering
last_updated = ""
if FEATURES_PATH.exists():
    import os
    from datetime import datetime
    mtime = os.path.getmtime(FEATURES_PATH)
    last_updated = datetime.fromtimestamp(mtime).strftime("%d %b %Y · %H:%M")

# ── Header layout ─────────────────────────────────────────────────────────────

hdr_l, hdr_r = st.columns([7, 1])
with hdr_l:
    st.markdown(f"""
    <div class='hero'>
        <div class='hero-badge'>⚡ MLOps Pipeline</div>
        <div class='hero-title'>RTE Load Forecasting</div>
        <div class='hero-sub'>
            End-to-end electricity demand forecasting for the France national grid.<br>
            Data is pulled daily from the RTE Open Data API, validated, and used to retrain
            three competing models. The best model is served automatically.
        </div>
        <div class='hero-meta'>
            <div class='hero-meta-item'><b>Data source</b> RTE Open Data API</div>
            <div class='hero-meta-item'><b>Coverage</b> Jul 2026 – present</div>
            <div class='hero-meta-item'><b>Interval</b> 15 minutes</div>
            <div class='hero-meta-item'><b>Last update</b> {last_updated}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with hdr_r:
    st.markdown("<div style='height:3.5rem'></div>", unsafe_allow_html=True)
    if st.button("↻ Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# ── Custom nav bar ─────────────────────────────────────────────────────────────

PAGES = ["Overview", "Model Performance", "Drift Report", "Predictions"]

if "page" not in st.session_state:
    st.session_state.page = "Overview"

st.markdown("<div class='nav-bar'>", unsafe_allow_html=True)
nav_cols = st.columns(len(PAGES))
for col, label in zip(nav_cols, PAGES):
    is_active = st.session_state.page == label
    with col:
        # Use custom CSS on the button to show active state
        if is_active:
            st.markdown(f"""
            <div style='background:#3b82f6;border-radius:8px;padding:0.45rem 0;
                        text-align:center;font-family:Inter,sans-serif;
                        font-size:0.88rem;font-weight:600;color:#fff;
                        cursor:pointer;user-select:none;'>{label}</div>
            """, unsafe_allow_html=True)
        else:
            if st.button(label, key=f"nav_{label}", use_container_width=True):
                st.session_state.page = label
                st.rerun()
st.markdown("</div>", unsafe_allow_html=True)

page = st.session_state.page


# ─────────────────────────────────────────────────────────────────────────────
# Page: Overview
# ─────────────────────────────────────────────────────────────────────────────

if page == "Overview":

    if not FEATURES_PATH.exists():
        st.error("No data found. Run the pipeline first.")
        st.stop()

    df     = load_features()
    cutoff = df["datetime"].max() - pd.Timedelta(days=7)
    recent = df[df["datetime"] >= cutoff]

    # KPI cards
    c1, c2, c3, c4 = st.columns(4)
    for col, val, label, sub in [
        (c1, f"{recent['load_mw'].iloc[-1]:,.0f} MW", "Current Load",   "Last recorded value"),
        (c2, f"{recent['load_mw'].mean():,.0f} MW",   "7-Day Average",  f"{len(recent):,} readings"),
        (c3, f"{recent['load_mw'].max():,.0f} MW",    "7-Day Peak",     "Highest this week"),
        (c4, f"{len(df):,}",                           "Total Records",  "In features.parquet"),
    ]:
        col.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-value'>{val}</div>
            <div class='kpi-label'>{label}</div>
            <div class='kpi-sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-label'>Electricity Load — Last 7 Days</div>", unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recent["datetime"], y=recent["load_mw"],
        mode="lines", line=dict(color="#3b82f6", width=1.8),
        fill="tozeroy", fillcolor="rgba(59,130,246,0.08)",
    ))
    fig.update_layout(height=300, **CHART_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("<div class='section-label'>Average Load by Hour of Day</div>", unsafe_allow_html=True)
        hourly = df.groupby("hour")["load_mw"].mean().reset_index()
        fig2   = go.Figure(go.Bar(
            x=hourly["hour"], y=hourly["load_mw"].round(0),
            marker_color="#6366f1", marker_line_width=0,
        ))
        fig2.update_layout(height=250, xaxis_title="Hour", yaxis_title="Avg Load (MW)", **CHART_LAYOUT)
        st.plotly_chart(fig2, use_container_width=True)

    with col_r:
        st.markdown("<div class='section-label'>Average Load by Day of Week</div>", unsafe_allow_html=True)
        day_map = {0:"Mon", 1:"Tue", 2:"Wed", 3:"Thu", 4:"Fri", 5:"Sat", 6:"Sun"}
        daily   = df.groupby("dayofweek")["load_mw"].mean().reset_index()
        daily["day"] = daily["dayofweek"].map(day_map)
        fig3 = go.Figure(go.Bar(
            x=daily["day"], y=daily["load_mw"].round(0),
            marker_color="#8b5cf6", marker_line_width=0,
        ))
        fig3.update_layout(height=250, xaxis_title="Day", yaxis_title="Avg Load (MW)", **CHART_LAYOUT)
        st.plotly_chart(fig3, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Page: Model Performance
# ─────────────────────────────────────────────────────────────────────────────

elif page == "Model Performance":
    try:
        df_runs = load_mlflow_runs()
        if df_runs.empty:
            st.info("No runs found. Run the training pipeline first.")
            st.stop()

        best = df_runs.loc[df_runs["MAPE (%)"].idxmin()]

        # Champion banner
        st.markdown(f"""
        <div class='champion-card'>
            <div class='champion-label'>Champion Model</div>
            <div class='champion-name'>{best['Model']}</div>
            <div class='champion-stats'>
                MAPE {best['MAPE (%)']:.4f}%
                &nbsp;·&nbsp; MAE {best['MAE (MW)']:,.1f} MW
                &nbsp;·&nbsp; RMSE {best['RMSE (MW)']:,.1f} MW
            </div>
        </div>
        """, unsafe_allow_html=True)

        col_l, col_r = st.columns([3, 2])

        with col_l:
            st.markdown("<div class='section-label'>All Models — Validation Metrics</div>", unsafe_allow_html=True)
            st.dataframe(df_runs, use_container_width=True, hide_index=True)

        with col_r:
            st.markdown("<div class='section-label'>MAPE Ranking (lower is better)</div>", unsafe_allow_html=True)

            max_mape = df_runs["MAPE (%)"].max()
            for i, row in df_runs.sort_values("MAPE (%)").reset_index(drop=True).iterrows():
                is_best  = row["Model"] == best["Model"]
                bar_pct  = int((row["MAPE (%)"] / max_mape) * 100)
                bar_color= "#34d399" if is_best else "#6366f1"
                rank_color = "#34d399" if is_best else "#64748b"
                st.markdown(f"""
                <div class='model-row'>
                    <div class='model-rank' style='color:{rank_color};'>#{i+1}</div>
                    <div style='flex:1;'>
                        <div class='model-name'>{row['Model']}</div>
                        <div class='model-bar' style='width:{bar_pct}%;background:{bar_color};'></div>
                    </div>
                    <div style='text-align:right;'>
                        <div style='font-size:1.05rem;font-weight:700;color:#f1f5f9;'>{row['MAPE (%)']:.4f}%</div>
                        <div style='font-size:0.72rem;color:#64748b;'>MAPE</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Could not load MLflow data: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Page: Drift Report
# ─────────────────────────────────────────────────────────────────────────────

elif page == "Drift Report":
    summary = load_drift_summary()

    if summary:
        share     = summary.get("share_drifted", 0)
        threshold = summary.get("threshold", 0.3)
        drifted   = summary.get("drift_detected", False)
        checked   = summary.get("checked_at", "N/A")[:10]

        status_color = "#f87171" if drifted else "#34d399"
        status_text  = "Drift Detected" if drifted else "Healthy"

        c1, c2, c3, c4 = st.columns(4)
        for col, val, label, sub, color in [
            (c1, status_text,       "Model Status",       f"Checked {checked}", status_color),
            (c2, f"{share:.1%}",    "Features Drifted",   "Share of all features", "#f1f5f9"),
            (c3, f"{threshold:.0%}","Drift Threshold",    "Triggers retrain above this", "#f1f5f9"),
            (c4, "5,475",           "Reference Rows",     "Historical training baseline", "#f1f5f9"),
        ]:
            col.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-value' style='color:{color};'>{val}</div>
                <div class='kpi-label'>{label}</div>
                <div class='kpi-sub'>{sub}</div>
            </div>""", unsafe_allow_html=True)
    else:
        st.warning("No drift summary found. Run: `uv run python src/monitoring/drift_report.py`")

    if REPORT_PATH.exists():
        st.markdown("<div class='section-label'>Full Evidently Report</div>", unsafe_allow_html=True)
        with open(REPORT_PATH) as f:
            html_content = f.read()
        st.components.v1.html(html_content, height=700, scrolling=True)
    else:
        st.warning("No drift report HTML found.")


# ─────────────────────────────────────────────────────────────────────────────
# Page: Predictions (BentoML)
# ─────────────────────────────────────────────────────────────────────────────

elif page == "Predictions":
    import requests as req

    BENTO_URL = "http://localhost:3000"

    # Check if BentoML is running
    try:
        health = req.get(f"{BENTO_URL}/healthz", timeout=2)
        bento_online = health.status_code == 200
    except Exception:
        bento_online = False

    # Status indicator
    if bento_online:
        st.markdown("""
        <div style='display:flex;align-items:center;gap:0.6rem;margin-bottom:1.5rem;'>
            <div style='width:10px;height:10px;border-radius:50%;background:#34d399;'></div>
            <span style='color:#34d399;font-size:0.85rem;font-weight:600;'>BentoML API is running</span>
            <span style='color:#475569;font-size:0.85rem;'>&nbsp;· localhost:3000</span>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='display:flex;align-items:center;gap:0.6rem;margin-bottom:0.5rem;'>
            <div style='width:10px;height:10px;border-radius:50%;background:#f87171;'></div>
            <span style='color:#f87171;font-size:0.85rem;font-weight:600;'>BentoML API is offline</span>
        </div>""", unsafe_allow_html=True)
        st.markdown("""
        <div style='background:#1e293b;border:1px solid #334155;border-radius:10px;
                    padding:1rem 1.2rem;margin-bottom:1.5rem;font-size:0.85rem;color:#94a3b8;'>
            Start the API server in a terminal:<br><br>
            <code style='background:#0f172a;padding:0.3rem 0.7rem;border-radius:6px;
                         color:#60a5fa;'>uv run bentoml serve src/serving/service.py:svc --reload</code>
        </div>""", unsafe_allow_html=True)

    # Pre-fill defaults from the latest row in features.parquet
    defaults = {
        "hour": 14, "dayofweek": 1, "month": 9, "is_holiday": 0,
        "load_mw_lag_1h": 52000.0, "load_mw_lag_24h": 51000.0,
        "load_mw_lag_168h": 50000.0, "load_mw_rolling_24h_mean": 51500.0,
        "load_mw_rolling_24h_std": 800.0,
    }
    if FEATURES_PATH.exists():
        df_feat = load_features()
        last    = df_feat.iloc[-1]
        defaults.update({
            "hour":                   int(last.get("hour", 14)),
            "dayofweek":              int(last.get("dayofweek", 1)),
            "month":                  int(last.get("month", 9)),
            "is_holiday":             int(last.get("is_holiday", 0)),
            "load_mw_lag_1h":         float(last.get("load_mw_lag_1h", 52000)),
            "load_mw_lag_24h":        float(last.get("load_mw_lag_24h", 51000)),
            "load_mw_lag_168h":       float(last.get("load_mw_lag_168h", 50000)),
            "load_mw_rolling_24h_mean": float(last.get("load_mw_rolling_24h_mean", 51500)),
            "load_mw_rolling_24h_std":  float(last.get("load_mw_rolling_24h_std", 800)),
        })

    st.markdown("<div class='section-label'>Input Features</div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#64748b;font-size:0.82rem;margin-bottom:1rem;'>Values are pre-filled from the latest data point. Adjust and click Predict.</div>", unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        hour       = st.slider("Hour of day",      0, 23,  defaults["hour"])
        dayofweek  = st.slider("Day of week",       0, 6,   defaults["dayofweek"], help="0=Monday, 6=Sunday")
        month      = st.slider("Month",             1, 12,  defaults["month"])
        is_holiday = st.selectbox("Is holiday?",    [0, 1], index=defaults["is_holiday"])
    with col_b:
        lag_1h   = st.number_input("Load 1h ago (MW)",   value=defaults["load_mw_lag_1h"],   step=100.0)
        lag_24h  = st.number_input("Load 24h ago (MW)",  value=defaults["load_mw_lag_24h"],  step=100.0)
        lag_168h = st.number_input("Load 7 days ago (MW)", value=defaults["load_mw_lag_168h"], step=100.0)
    with col_c:
        roll_mean = st.number_input("24h Rolling Mean (MW)", value=defaults["load_mw_rolling_24h_mean"], step=100.0)
        roll_std  = st.number_input("24h Rolling Std (MW)",  value=defaults["load_mw_rolling_24h_std"],  step=10.0)

    st.markdown("")
    if st.button("Get Prediction", use_container_width=False, disabled=not bento_online):
        payload = {
            "input_data": {
                "hour": hour, "dayofweek": dayofweek, "month": month, "is_holiday": is_holiday,
                "load_mw_lag_1h": lag_1h, "load_mw_lag_24h": lag_24h,
                "load_mw_lag_168h": lag_168h, "load_mw_rolling_24h_mean": roll_mean,
                "load_mw_rolling_24h_std": roll_std,
            }
        }
        try:
            resp = req.post(f"{BENTO_URL}/predict", json=payload, timeout=10)
            resp.raise_for_status()
            result = resp.json()
            pred   = result.get("predicted_load_mw", 0)

            st.markdown(f"""
            <div style='background:linear-gradient(135deg,#1e3a5f 0%,#0f172a 100%);
                        border:1px solid #1d4ed8;border-radius:14px;
                        padding:1.5rem 2rem;margin-top:1rem;'>
                <div style='font-size:0.72rem;font-weight:700;color:#60a5fa;
                            text-transform:uppercase;letter-spacing:0.1em;'>Predicted Load</div>
                <div style='font-size:3rem;font-weight:700;color:#f1f5f9;
                            line-height:1.1;margin:0.3rem 0;'>{pred:,.0f} <span style='font-size:1.2rem;color:#60a5fa;'>MW</span></div>
                <div style='font-size:0.82rem;color:#64748b;'>Served by {result.get('model_name','champion')} via BentoML</div>
            </div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
    elif not bento_online:
        st.markdown("<div style='color:#64748b;font-size:0.85rem;'>Start the BentoML server to enable predictions.</div>", unsafe_allow_html=True)

