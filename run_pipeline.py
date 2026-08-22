"""
run_pipeline.py — One-command full pipeline execution

Runs all 6 stages in sequence:
  Stage 1 — Data ingestion and validation
  Stage 2 — Feature engineering and feature store
  Stage 3 — Model training with MLflow tracking
  Stage 4 — Model evaluation and registry promotion
  Stage 6 — Drift monitoring

Usage:  python run_pipeline.py
"""

import os
import sys
import time
import logging

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(PROJECT_ROOT, "models", "pipeline.log"), mode="a"),
    ]
)
log = logging.getLogger(__name__)


def run():
    os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)

    log.info("=" * 60)
    log.info("Manufacturing MLOps Pipeline — Full Run")
    log.info("=" * 60)

    start_total = time.time()

    # ── Stage 1: Ingestion and validation ────────────────────────────
    log.info("\n>>> STAGE 1: Data Ingestion and Validation")
    t = time.time()
    from pipeline.ingest import run as ingest_run
    raw_df, validation = ingest_run(n_cuts=80, seed=42, batch_tag="pipeline_run")
    if not validation.passed:
        log.error("Pipeline aborted — data validation failed.")
        sys.exit(1)
    log.info(f"    Stage 1 complete ({time.time()-t:.1f}s)")

    # ── Stage 2: Feature engineering ─────────────────────────────────
    log.info("\n>>> STAGE 2: Feature Engineering")
    t = time.time()
    from pipeline.features import run as features_run
    feat_df, feat_path = features_run(raw_df=raw_df, tag="pipeline_run")
    log.info(f"    Stage 2 complete ({time.time()-t:.1f}s)")

    # ── Stage 3: Model training ───────────────────────────────────────
    log.info("\n>>> STAGE 3: Model Training")
    t = time.time()
    from pipeline.train import run as train_run
    results = train_run(feat_df=feat_df)
    best = max(results, key=lambda r: r["cv_f1"])
    log.info(f"    Best model: {best['name']} (CV F1: {best['cv_f1']:.4f})")
    log.info(f"    Stage 3 complete ({time.time()-t:.1f}s)")

    # ── Stage 4: Evaluation and registry ─────────────────────────────
    log.info("\n>>> STAGE 4: Evaluation and Model Registry")
    t = time.time()
    from pipeline.evaluate import run as evaluate_run
    version = evaluate_run(feat_df=feat_df)
    if version is None:
        log.error("Pipeline aborted — model did not pass quality gate.")
        sys.exit(1)
    log.info(f"    Production model version: {version}")
    log.info(f"    Stage 4 complete ({time.time()-t:.1f}s)")

    # ── Stage 6: Drift monitoring ─────────────────────────────────────
    log.info("\n>>> STAGE 6: Drift Monitoring")
    t = time.time()
    from pipeline.monitor import run as monitor_run
    drift_summary = monitor_run(ref_df=feat_df)
    log.info(f"    Drift rate: {drift_summary['drift_rate']:.1%}")
    log.info(f"    Retrain recommended: {drift_summary['retrain_recommended']}")
    log.info(f"    Stage 6 complete ({time.time()-t:.1f}s)")

    # ── Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - start_total
    log.info("\n" + "=" * 60)
    log.info(f"Pipeline complete in {elapsed:.1f}s")
    log.info(f"  Production model: v{version} ({best['name']})")
    log.info(f"  CV F1:            {best['cv_f1']:.4f}")
    log.info(f"  Drift status:     {'ALERT' if drift_summary['retrain_recommended'] else 'Stable'}")
    log.info("=" * 60)
    log.info("\nNext steps:")
    log.info("  Dashboard:  streamlit run dashboard/app.py")
    log.info("  API:        uvicorn pipeline.serve:app --port 8000")
    log.info("  MLflow UI:  mlflow ui --backend-store-uri " +
             f"sqlite:///{os.path.join(PROJECT_ROOT, 'models', 'mlflow.db')}")


if __name__ == "__main__":
    run()
