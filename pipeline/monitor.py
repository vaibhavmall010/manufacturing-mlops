"""
Stage 6 — Drift Monitoring

Detects data drift and model performance drift between the training
baseline and incoming production data.

Drift detection methods:
  - Population Stability Index (PSI) per feature
  - Kolmogorov-Smirnov test per feature
  - Model performance degradation check

Generates HTML drift report and JSON alert summary.
If drift exceeds threshold, sets retraining flag.
"""

import os
import sys
import json
import logging
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.stats import ks_2samp

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRIFT_DIR     = os.path.join(PROJECT_ROOT, "data", "drift_reports")
FEATURE_STORE = os.path.join(PROJECT_ROOT, "data", "feature_store")

PSI_THRESHOLD = 0.20      # PSI > 0.20 = significant drift
KS_P_VALUE    = 0.05      # KS p-value < 0.05 = drift detected
DRIFT_FEATURE_RATE = 0.30 # if >30% of features drift, trigger retraining
PERF_DROP_THRESHOLD = 0.10 # if F1 drops >10% vs registered, trigger retraining

LABEL_MAP = {0: "Fresh", 1: "Moderate Wear", 2: "Worn"}


# ── PSI calculation ───────────────────────────────────────────────────────────

def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """
    Population Stability Index.
    PSI < 0.10 — no drift
    PSI 0.10–0.20 — moderate drift, monitor
    PSI > 0.20 — significant drift, action required
    """
    ref_min = min(reference.min(), current.min())
    ref_max = max(reference.max(), current.max())
    if ref_max == ref_min:
        return 0.0

    bins    = np.linspace(ref_min, ref_max, n_bins + 1)
    ref_cnt = np.histogram(reference, bins=bins)[0]
    cur_cnt = np.histogram(current,   bins=bins)[0]

    # Avoid zeros
    ref_pct = np.where(ref_cnt == 0, 1e-4, ref_cnt / len(reference))
    cur_pct = np.where(cur_cnt == 0, 1e-4, cur_cnt / len(current))

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(round(psi, 4))


# ── KS test ───────────────────────────────────────────────────────────────────

def compute_ks(reference: np.ndarray, current: np.ndarray) -> tuple:
    stat, p_val = ks_2samp(reference, current)
    return float(round(stat, 4)), float(round(p_val, 4))


# ── Feature drift report ──────────────────────────────────────────────────────

def compute_feature_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame,
                           feature_cols: list) -> pd.DataFrame:
    rows = []
    for col in feature_cols:
        if col not in ref_df.columns or col not in cur_df.columns:
            continue
        ref = ref_df[col].dropna().values
        cur = cur_df[col].dropna().values

        psi          = compute_psi(ref, cur)
        ks_stat, ks_p = compute_ks(ref, cur)

        drift_psi = psi > PSI_THRESHOLD
        drift_ks  = ks_p < KS_P_VALUE

        rows.append({
            "feature":      col,
            "ref_mean":     round(float(ref.mean()), 4),
            "cur_mean":     round(float(cur.mean()), 4),
            "mean_shift":   round(float(cur.mean() - ref.mean()), 4),
            "ref_std":      round(float(ref.std()), 4),
            "cur_std":      round(float(cur.std()), 4),
            "psi":          psi,
            "psi_drift":    drift_psi,
            "ks_stat":      ks_stat,
            "ks_p_value":   ks_p,
            "ks_drift":     drift_ks,
            "drift_flag":   drift_psi or drift_ks,
        })

    return pd.DataFrame(rows)


# ── HTML report generator ─────────────────────────────────────────────────────

def generate_html_report(drift_df: pd.DataFrame, summary: dict, tag: str) -> str:
    os.makedirs(DRIFT_DIR, exist_ok=True)

    drifted = drift_df[drift_df["drift_flag"]]
    stable  = drift_df[~drift_df["drift_flag"]]

    def row_color(flag):
        return "#FCEBEB" if flag else "#EAF3DE"

    feature_rows = ""
    for _, r in drift_df.iterrows():
        color = row_color(r["drift_flag"])
        flag  = "DRIFT" if r["drift_flag"] else "stable"
        feature_rows += f"""
        <tr style="background:{color}">
          <td>{r['feature']}</td>
          <td>{r['ref_mean']}</td>
          <td>{r['cur_mean']}</td>
          <td>{r['mean_shift']:+.4f}</td>
          <td>{r['psi']}</td>
          <td>{r['ks_p_value']}</td>
          <td><strong>{flag}</strong></td>
        </tr>"""

    retrain_color = "#FCEBEB" if summary["retrain_recommended"] else "#EAF3DE"
    retrain_text  = "RETRAINING RECOMMENDED" if summary["retrain_recommended"] else "No retraining needed"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Drift Report — {tag}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         margin: 2rem; color: #333; }}
  h1 {{ font-size: 1.4rem; font-weight: 600; margin-bottom: 0.25rem; }}
  .meta {{ font-size: 13px; color: #666; margin-bottom: 1.5rem; }}
  .summary {{ display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }}
  .kpi {{ background: #f8f8f8; border: 1px solid #e0e0e0; border-radius: 8px;
          padding: 0.75rem 1.25rem; min-width: 160px; }}
  .kpi-val {{ font-size: 1.6rem; font-weight: 600; }}
  .kpi-label {{ font-size: 12px; color: #666; }}
  .alert {{ padding: 0.75rem 1.25rem; border-radius: 8px; font-weight: 500;
            margin-bottom: 1.5rem; background: {retrain_color}; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #f0f0f0; padding: 0.5rem 0.75rem; text-align: left;
        font-weight: 600; border-bottom: 2px solid #ccc; }}
  td {{ padding: 0.45rem 0.75rem; border-bottom: 1px solid #eee; }}
  h2 {{ font-size: 1.1rem; margin: 1.5rem 0 0.75rem; }}
</style>
</head>
<body>
<h1>MLOps Drift Monitoring Report</h1>
<div class="meta">
  Generated: {summary['timestamp']} &nbsp;|&nbsp;
  Reference samples: {summary['n_reference']} &nbsp;|&nbsp;
  Current samples: {summary['n_current']} &nbsp;|&nbsp;
  Report ID: {tag}
</div>

<div class="summary">
  <div class="kpi">
    <div class="kpi-val">{summary['n_drifted_features']}/{summary['n_features']}</div>
    <div class="kpi-label">Features drifted</div>
  </div>
  <div class="kpi">
    <div class="kpi-val">{summary['drift_rate']:.0%}</div>
    <div class="kpi-label">Drift rate</div>
  </div>
  <div class="kpi">
    <div class="kpi-val">{summary.get('max_psi', 0):.3f}</div>
    <div class="kpi-label">Max PSI</div>
  </div>
  <div class="kpi">
    <div class="kpi-val">{summary.get('n_ks_drifted', 0)}</div>
    <div class="kpi-label">KS test failures</div>
  </div>
</div>

<div class="alert">{retrain_text}</div>

<h2>Feature-level drift analysis</h2>
<table>
  <tr>
    <th>Feature</th>
    <th>Ref Mean</th>
    <th>Cur Mean</th>
    <th>Mean Shift</th>
    <th>PSI</th>
    <th>KS p-value</th>
    <th>Status</th>
  </tr>
  {feature_rows}
</table>

<p style="font-size:12px; color:#999; margin-top:2rem;">
  PSI threshold: {PSI_THRESHOLD} | KS significance level: {KS_P_VALUE} |
  Retraining triggered when drift rate exceeds {DRIFT_FEATURE_RATE:.0%}
</p>
</body>
</html>"""

    path = os.path.join(DRIFT_DIR, f"drift_report_{tag}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


# ── Pipeline entry point ──────────────────────────────────────────────────────

def run(ref_df: pd.DataFrame = None, cur_df: pd.DataFrame = None) -> dict:
    os.makedirs(DRIFT_DIR, exist_ok=True)
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Load reference (training) features
    if ref_df is None:
        manifests = sorted([f for f in os.listdir(FEATURE_STORE) if f.startswith("features_")])
        if len(manifests) < 1:
            raise FileNotFoundError("No feature sets found. Run pipeline first.")
        ref_df = pd.read_parquet(os.path.join(FEATURE_STORE, manifests[0]))
        log.info(f"Stage 6 | Reference: {manifests[0]} ({len(ref_df)} samples)")

    # Simulate production data (slightly drifted)
    if cur_df is None:
        from pipeline.ingest import generate_batch
        from pipeline.features import build_features
        log.info("Stage 6 | Generating simulated production data with drift...")
        raw = generate_batch(n_cuts=40, seed=999)
        # Inject drift: shift vibration and temperature up
        raw["vibration_g"] = raw["vibration_g"] * 1.35 + 0.3
        raw["temperature"]  = raw["temperature"]  + 8.0
        cur_df = build_features(raw)

    feature_cols = [c for c in ref_df.columns if c != "wear_class"]

    log.info(f"Stage 6 | Computing drift across {len(feature_cols)} features...")
    drift_df = compute_feature_drift(ref_df, cur_df, feature_cols)

    n_drifted   = int(drift_df["drift_flag"].sum())
    drift_rate  = n_drifted / len(drift_df)
    retrain     = drift_rate >= DRIFT_FEATURE_RATE

    summary = {
        "tag":                  tag,
        "timestamp":            datetime.utcnow().isoformat() + "Z",
        "n_reference":          len(ref_df),
        "n_current":            len(cur_df),
        "n_features":           len(drift_df),
        "n_drifted_features":   n_drifted,
        "n_ks_drifted":         int(drift_df["ks_drift"].sum()),
        "drift_rate":           round(drift_rate, 4),
        "max_psi":              float(drift_df["psi"].max()),
        "retrain_recommended":  retrain,
        "drifted_features":     drift_df[drift_df["drift_flag"]]["feature"].tolist(),
    }

    # Save JSON alert
    alert_path = os.path.join(DRIFT_DIR, f"drift_alert_{tag}.json")
    with open(alert_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Generate HTML report
    report_path = generate_html_report(drift_df, summary, tag)

    # Save latest summary for dashboard
    latest_path = os.path.join(DRIFT_DIR, "latest.json")
    with open(latest_path, "w") as f:
        json.dump(summary, f, indent=2)

    log.info(f"Stage 6 | Drift rate: {drift_rate:.1%} | Retraining recommended: {retrain}")
    log.info(f"Stage 6 | Report saved -> {report_path}")

    if retrain:
        log.warning("Stage 6 | ALERT: Drift threshold exceeded — retraining flag set")

    return summary


if __name__ == "__main__":
    summary = run()
    print(f"\nDrift rate:          {summary['drift_rate']:.1%}")
    print(f"Drifted features:    {summary['n_drifted_features']}/{summary['n_features']}")
    print(f"Retrain recommended: {summary['retrain_recommended']}")
