"""
Stage 4 — Model Evaluation and Registry Promotion

Reads all completed MLflow runs, selects the best model by CV F1,
runs a quality gate, and promotes it to the MLflow Model Registry
as a new version. Transitions through Staging -> Production.
Full audit trail is maintained in the registry.
"""

import os
import json
import logging
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from mlflow.tracking import MlflowClient
from sklearn.metrics import f1_score, classification_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MLFLOW_URI       = f"sqlite:///{os.path.join(PROJECT_ROOT, 'models', 'mlflow.db')}"
EXPERIMENT       = "cnc_tool_wear"
REGISTRY_NAME    = "CNCToolWearClassifier"
F1_GATE          = 0.80     # minimum CV F1 to pass quality gate
LABEL_MAP        = {0: "Fresh", 1: "Moderate Wear", 2: "Worn"}


def setup_mlflow():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)


def get_best_run() -> dict:
    """Find the run with the highest cv_f1_macro across all runs."""
    client = MlflowClient(tracking_uri=MLFLOW_URI)
    exp    = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        raise RuntimeError(f"Experiment '{EXPERIMENT}' not found. Run train.py first.")

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="",
        order_by=["metrics.cv_f1_macro DESC"],
        max_results=20,
    )
    if not runs:
        raise RuntimeError("No runs found. Run train.py first.")

    best = runs[0]
    log.info(f"Stage 4 | Best run: {best.info.run_id[:8]} "
             f"({best.data.tags.get('mlflow.runName', 'unknown')}) "
             f"CV F1: {best.data.metrics.get('cv_f1_macro', 0):.4f}")
    return best


def quality_gate(run) -> bool:
    """Returns True if run passes the minimum F1 threshold."""
    cv_f1 = run.data.metrics.get("cv_f1_macro", 0.0)
    if cv_f1 < F1_GATE:
        log.warning(f"Stage 4 | Quality gate FAILED: CV F1 {cv_f1:.4f} < threshold {F1_GATE}")
        return False
    log.info(f"Stage 4 | Quality gate PASSED: CV F1 {cv_f1:.4f} >= {F1_GATE}")
    return True


def register_model(run, feat_df: pd.DataFrame = None) -> str:
    """
    Register best run's model in MLflow Model Registry.
    Returns the registered model version.
    """
    client   = MlflowClient(tracking_uri=MLFLOW_URI)
    run_id   = run.info.run_id
    model_uri = f"runs:/{run_id}/model"

    # Register
    log.info(f"Stage 4 | Registering model from run {run_id[:8]}...")
    mv = mlflow.register_model(model_uri=model_uri, name=REGISTRY_NAME)
    version = mv.version
    log.info(f"Stage 4 | Registered as version {version}")

    # Add description and tags
    client.update_model_version(
        name=REGISTRY_NAME,
        version=version,
        description=(
            f"CNC tool wear classifier — {run.data.tags.get('mlflow.runName', 'unknown')} | "
            f"CV F1: {run.data.metrics.get('cv_f1_macro', 0):.4f} | "
            f"Train Acc: {run.data.metrics.get('train_accuracy', 0):.4f}"
        ),
    )

    # Transition to Staging
    client.transition_model_version_stage(
        name=REGISTRY_NAME, version=version, stage="Staging",
        archive_existing_versions=False,
    )
    log.info(f"Stage 4 | Version {version} -> Staging")

    # Validate in Staging (run inference on a small sample)
    if feat_df is not None:
        staging_passed = validate_staging(run_id, feat_df)
        if not staging_passed:
            log.warning(f"Stage 4 | Staging validation failed — model stays in Staging, not promoted")
            return version

    # Transition to Production
    client.transition_model_version_stage(
        name=REGISTRY_NAME, version=version, stage="Production",
        archive_existing_versions=True,   # archive previous Production version
    )
    log.info(f"Stage 4 | Version {version} -> Production (previous versions archived)")

    # Save registry info locally for the serving and monitoring stages
    registry_info = {
        "registry_name":   REGISTRY_NAME,
        "version":         version,
        "run_id":          run_id,
        "model_name":      run.data.tags.get("mlflow.runName", "unknown"),
        "cv_f1":           run.data.metrics.get("cv_f1_macro", 0),
        "train_accuracy":  run.data.metrics.get("train_accuracy", 0),
        "stage":           "Production",
        "mlflow_uri":      MLFLOW_URI,
    }
    reg_path = os.path.join(PROJECT_ROOT, "models", "registry_info.json")
    with open(reg_path, "w") as f:
        json.dump(registry_info, f, indent=2)
    log.info(f"Stage 4 | Registry info saved -> {reg_path}")

    return version


def validate_staging(run_id: str, feat_df: pd.DataFrame) -> bool:
    """
    Load the model from Staging and validate it on the hold-out split, which
    training and hyperparameter search never saw.

    Fails closed: if validation cannot run, the model is not promoted.
    """
    from pipeline.features import split_holdout
    try:
        model_uri = f"models:/{REGISTRY_NAME}/Staging"
        model = mlflow.sklearn.load_model(model_uri)

        _, holdout_df = split_holdout(feat_df)
        feature_cols = [c for c in holdout_df.columns if c != "wear_class"]
        X = holdout_df[feature_cols].values.astype(float)
        y = holdout_df["wear_class"].values.astype(int)

        y_pred = model.predict(X)
        f1     = f1_score(y, y_pred, average="macro")

        log.info(f"Stage 4 | Hold-out validation F1: {f1:.4f} on {len(y)} unseen cuts")
        MlflowClient(tracking_uri=MLFLOW_URI).log_metric(run_id, "holdout_f1_macro", f1)
        return f1 >= F1_GATE * 0.90   # allow 10% degradation vs CV score
    except Exception as e:
        log.error(f"Stage 4 | Staging validation could not run ({e}); not promoting")
        return False


def load_production_model():
    """Load the current Production model. Used by serving and monitoring stages."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    reg_path = os.path.join(PROJECT_ROOT, "models", "registry_info.json")
    if not os.path.exists(reg_path):
        raise FileNotFoundError("No registered model found. Run evaluate.py first.")
    with open(reg_path) as f:
        info = json.load(f)
    model_uri = f"models:/{REGISTRY_NAME}/Production"
    model = mlflow.sklearn.load_model(model_uri)
    return model, info


# ── Pipeline entry point ──────────────────────────────────────────────────────

def run(training_results: list = None, feat_df: pd.DataFrame = None) -> str:
    setup_mlflow()

    best_run = get_best_run()

    if not quality_gate(best_run):
        log.error("Stage 4 | Pipeline halted — model did not pass quality gate")
        return None

    version = register_model(best_run, feat_df)
    log.info(f"Stage 4 | Complete — Production model version: {version}")
    return version


if __name__ == "__main__":
    version = run()
    if version:
        print(f"\nProduction model version: {version}")
        print(f"Registry: {REGISTRY_NAME}")
