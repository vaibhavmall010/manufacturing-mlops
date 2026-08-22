"""
Stage 7 — MLOps Orchestration Dashboard

Streamlit dashboard providing a unified view of the entire pipeline:
  - Live model performance and registry status
  - MLflow experiment history and run comparison
  - Data and model drift monitoring status
  - One-click pipeline retraining trigger
  - Feature store versioning history
"""

import os
import sys
import json
import subprocess
import logging
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

st.set_page_config(
    page_title="Manufacturing MLOps Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR    = os.path.join(PROJECT_ROOT, "models")
DRIFT_DIR     = os.path.join(PROJECT_ROOT, "data", "drift_reports")
FEATURE_STORE = os.path.join(PROJECT_ROOT, "data", "feature_store")
RAW_DIR       = os.path.join(PROJECT_ROOT, "data", "raw")
MLFLOW_URI    = f"sqlite:///{os.path.join(MODELS_DIR, 'mlflow.db')}"
LABEL_MAP     = {0: "Fresh", 1: "Moderate Wear", 2: "Worn"}


# ── Data loaders ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=15)
def load_registry_info():
    path = os.path.join(MODELS_DIR, "registry_info.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_data(ttl=15)
def load_training_summary():
    path = os.path.join(MODELS_DIR, "training_summary.json")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


@st.cache_data(ttl=15)
def load_drift_latest():
    path = os.path.join(DRIFT_DIR, "latest.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_data(ttl=15)
def load_mlflow_runs():
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        mlflow.set_tracking_uri(MLFLOW_URI)
        client = MlflowClient(tracking_uri=MLFLOW_URI)
        exp    = client.get_experiment_by_name("cnc_tool_wear")
        if exp is None:
            return pd.DataFrame()
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["metrics.cv_f1_macro DESC"],
            max_results=50,
        )
        rows = []
        for r in runs:
            rows.append({
                "run_id":       r.info.run_id[:8],
                "model":        r.data.tags.get("mlflow.runName", "unknown"),
                "cv_f1":        round(r.data.metrics.get("cv_f1_macro", 0), 4),
                "train_acc":    round(r.data.metrics.get("train_accuracy", 0), 4),
                "n_samples":    r.data.params.get("n_samples", ""),
                "n_features":   r.data.params.get("n_features", ""),
                "status":       r.info.status,
                "start_time":   pd.to_datetime(r.info.start_time, unit="ms").strftime("%Y-%m-%d %H:%M"),
            })
        return pd.DataFrame(rows)
    except Exception as e:
        return pd.DataFrame()


@st.cache_data(ttl=15)
def load_feature_versions():
    if not os.path.exists(FEATURE_STORE):
        return []
    manifests = sorted([f for f in os.listdir(FEATURE_STORE) if f.startswith("manifest_")], reverse=True)
    versions = []
    for m in manifests[:10]:
        with open(os.path.join(FEATURE_STORE, m)) as f:
            versions.append(json.load(f))
    return versions


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar():
    st.sidebar.markdown("## Manufacturing MLOps")
    st.sidebar.markdown("End-to-end ML pipeline for CNC tool wear prediction.")
    st.sidebar.markdown("---")

    st.sidebar.markdown("### Pipeline stages")
    stages = [
        "1 — Data Ingestion and Validation",
        "2 — Feature Engineering and Store",
        "3 — Model Training (MLflow)",
        "4 — Evaluation and Registry",
        "5 — FastAPI Serving",
        "6 — Drift Monitoring",
        "7 — This Dashboard",
    ]
    for s in stages:
        st.sidebar.markdown(f"- {s}")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Quick links")
    st.sidebar.markdown(f"[MLflow UI](http://localhost:5000)")
    st.sidebar.markdown(f"[Prediction API](http://localhost:8000/docs)")


# ── KPI cards ─────────────────────────────────────────────────────────────────

def render_kpis(registry, drift, runs_df):
    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        if registry:
            st.metric("Production Model", registry.get("model_name", "—"))
        else:
            st.metric("Production Model", "None")

    with c2:
        if registry:
            st.metric("Model Version", f"v{registry.get('version', '—')}")
        else:
            st.metric("Model Version", "—")

    with c3:
        if registry:
            st.metric("CV F1 Score", f"{registry.get('cv_f1', 0):.4f}")
        else:
            st.metric("CV F1 Score", "—")

    with c4:
        if drift:
            color = "inverse" if drift.get("retrain_recommended") else "normal"
            st.metric(
                "Drift Status",
                "RETRAIN" if drift.get("retrain_recommended") else "Stable",
                delta=f"{drift.get('drift_rate', 0):.0%} features drifted",
                delta_color=color,
            )
        else:
            st.metric("Drift Status", "No data")

    with c5:
        n_runs = len(runs_df) if not runs_df.empty else 0
        st.metric("Total MLflow Runs", n_runs)


# ── Experiment history tab ─────────────────────────────────────────────────────

def render_experiments(runs_df):
    st.subheader("Experiment History")

    if runs_df.empty:
        st.info("No MLflow runs found. Run python run_pipeline.py to start the pipeline.")
        return

    # F1 comparison chart
    fig = go.Figure()
    for model_name in runs_df["model"].unique():
        subset = runs_df[runs_df["model"] == model_name].sort_values("start_time")
        fig.add_trace(go.Scatter(
            x=subset["start_time"],
            y=subset["cv_f1"],
            mode="markers+lines",
            name=model_name,
            marker=dict(size=8),
        ))
    fig.update_layout(
        title="CV F1-macro across all runs",
        xaxis_title="Run time",
        yaxis_title="CV F1-macro",
        yaxis=dict(range=[0.5, 1.05]),
        height=320,
        margin=dict(l=0, r=0, t=40, b=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Runs table
    st.dataframe(
        runs_df.style.highlight_max(subset=["cv_f1", "train_acc"], color="#EAF3DE"),
        use_container_width=True,
        hide_index=True,
    )


# ── Drift monitoring tab ──────────────────────────────────────────────────────

def render_drift(drift):
    st.subheader("Data Drift Monitor")

    if drift is None:
        st.info("No drift reports found. Run python run_pipeline.py to generate a report.")
        return

    col1, col2 = st.columns(2)

    with col1:
        status_color = "#FCEBEB" if drift.get("retrain_recommended") else "#EAF3DE"
        status_text  = "Retraining Recommended" if drift.get("retrain_recommended") else "Data Distribution Stable"
        st.markdown(
            f"""<div style="background:{status_color}; border-radius:8px;
                            padding:1rem 1.25rem; margin-bottom:1rem;">
                <h3 style="margin:0;">{status_text}</h3>
                <p style="margin:0.4rem 0 0; font-size:13px; color:#555;">
                    {drift.get('n_drifted_features', 0)} of {drift.get('n_features', 0)} features drifted
                    ({drift.get('drift_rate', 0):.0%}) &nbsp;|&nbsp;
                    Max PSI: {drift.get('max_psi', 0):.3f}
                </p>
                <p style="margin:0.2rem 0 0; font-size:12px; color:#777;">
                    Last checked: {drift.get('timestamp', 'unknown')}
                </p>
            </div>""",
            unsafe_allow_html=True,
        )

        # Drifted features
        if drift.get("drifted_features"):
            st.markdown("**Drifted features:**")
            for feat in drift["drifted_features"][:10]:
                st.markdown(f"- `{feat}`")

    with col2:
        # Drift gauge
        rate = drift.get("drift_rate", 0)
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=rate * 100,
            title={"text": "Drift Rate (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": "#E24B4A" if rate > 0.30 else "#EF9F27" if rate > 0.10 else "#2ecc71"},
                "steps": [
                    {"range": [0, 10],  "color": "#EAF3DE"},
                    {"range": [10, 30], "color": "#FAEEDA"},
                    {"range": [30, 100],"color": "#FCEBEB"},
                ],
                "threshold": {
                    "line": {"color": "#E24B4A", "width": 3},
                    "thickness": 0.8,
                    "value": 30,
                },
            },
        ))
        fig.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=20),
                          paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    # Show latest HTML report inline
    reports = sorted([f for f in os.listdir(DRIFT_DIR) if f.endswith(".html")], reverse=True)
    if reports:
        with st.expander("View full drift report"):
            with open(os.path.join(DRIFT_DIR, reports[0]), "r") as f:
                st.components.v1.html(f.read(), height=600, scrolling=True)


# ── Feature store tab ─────────────────────────────────────────────────────────

def render_feature_store(versions):
    st.subheader("Feature Store")
    if not versions:
        st.info("No feature versions found.")
        return

    for v in versions[:5]:
        with st.expander(f"Version {v.get('version', '?')}  |  {v.get('n_samples')} samples  x  {v.get('n_features')} features"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Feature hash:** `{v.get('feature_hash')}`")
                st.markdown(f"**Samples:** {v.get('n_samples')}")
                st.markdown(f"**Features:** {v.get('n_features')}")
                st.markdown(f"**Class distribution:** {v.get('class_dist')}")
            with col2:
                st.markdown("**Feature columns (first 15):**")
                for col in (v.get("feature_cols") or [])[:15]:
                    st.markdown(f"- `{col}`")


# ── Retraining trigger ────────────────────────────────────────────────────────

def render_retraining():
    st.subheader("Pipeline Control")
    st.markdown(
        "Trigger a full pipeline rerun: data ingestion, feature extraction, "
        "model training, evaluation, registry promotion, and drift monitoring."
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("Run Full Pipeline", type="primary", use_container_width=True):
            with st.spinner("Running pipeline... (this may take 1-2 minutes)"):
                try:
                    result = subprocess.run(
                        [sys.executable, os.path.join(PROJECT_ROOT, "run_pipeline.py")],
                        capture_output=True, text=True, timeout=300
                    )
                    if result.returncode == 0:
                        st.success("Pipeline completed successfully.")
                        st.cache_data.clear()
                        st.rerun()
                    else:
                        st.error("Pipeline failed.")
                        st.code(result.stderr[-3000:], language="bash")
                except subprocess.TimeoutExpired:
                    st.warning("Pipeline timed out after 5 minutes.")
                except Exception as e:
                    st.error(f"Error: {e}")

    with col2:
        st.markdown(
            "Or run individual stages from the command line:\n"
            "```bash\n"
            "python pipeline/ingest.py    # Stage 1\n"
            "python pipeline/features.py  # Stage 2\n"
            "python pipeline/train.py     # Stage 3\n"
            "python pipeline/evaluate.py  # Stage 4\n"
            "python pipeline/monitor.py   # Stage 6\n"
            "```"
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    render_sidebar()

    st.markdown("# Manufacturing MLOps Dashboard")
    st.markdown(
        "End-to-end ML pipeline monitoring for CNC tool wear prediction. "
        "Tracks experiments, model registry state, data drift, and pipeline health."
    )
    st.markdown("---")

    registry = load_registry_info()
    drift    = load_drift_latest()
    runs_df  = load_mlflow_runs()
    versions = load_feature_versions()

    render_kpis(registry, drift, runs_df)
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Experiment History",
        "Drift Monitor",
        "Feature Store",
        "Pipeline Control",
    ])

    with tab1:
        render_experiments(runs_df)
    with tab2:
        render_drift(drift)
    with tab3:
        render_feature_store(versions)
    with tab4:
        render_retraining()


if __name__ == "__main__":
    main()
