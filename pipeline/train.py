"""
Stage 3 — Model Training with MLflow Experiment Tracking

Trains Random Forest, XGBoost, and SVM models.
Every run is logged to MLflow: parameters, metrics, confusion matrix,
feature importance, and the model artifact itself.
Best model is identified by F1-macro score.
"""

import os
import json
import logging
import warnings
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    f1_score, accuracy_score, classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    logging.warning("XGBoost not installed — skipping XGB model")

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MLFLOW_URI    = f"sqlite:///{os.path.join(PROJECT_ROOT, 'models', 'mlflow.db')}"
EXPERIMENT    = "cnc_tool_wear"
LABEL_MAP     = {0: "Fresh", 1: "Moderate Wear", 2: "Worn"}


# ── MLflow setup ──────────────────────────────────────────────────────────────

def setup_mlflow():
    os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    log.info(f"Stage 3 | MLflow tracking URI: {MLFLOW_URI}")


# ── Confusion matrix artifact ─────────────────────────────────────────────────

def log_confusion_matrix(y_true, y_pred, labels, run_name: str):
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("Actual", fontsize=10)
    ax.set_title(f"Confusion Matrix — {run_name}", fontsize=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    path = os.path.join(PROJECT_ROOT, "models", f"cm_{run_name}.png")
    plt.savefig(path, dpi=100)
    plt.close()
    mlflow.log_artifact(path)
    return path


# ── Model definitions ─────────────────────────────────────────────────────────

def get_model_configs():
    configs = [
        {
            "name": "random_forest",
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("model", RandomForestClassifier(random_state=42, n_jobs=-1)),
            ]),
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth":    [8, 12, None],
                "model__min_samples_leaf": [1, 2],
            },
        },
        {
            "name": "svm_rbf",
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC(kernel="rbf", probability=True, random_state=42)),
            ]),
            "param_grid": {
                "model__C":     [1, 10, 50],
                "model__gamma": ["scale", "auto"],
            },
        },
    ]
    if HAS_XGB:
        configs.append({
            "name": "xgboost",
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("model", XGBClassifier(
                    random_state=42, n_jobs=-1,
                    eval_metric="mlogloss", verbosity=0,
                )),
            ]),
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth":    [4, 6],
                "model__learning_rate": [0.05, 0.1],
            },
        })
    return configs


# ── Training run ──────────────────────────────────────────────────────────────

def train_model(config: dict, X: np.ndarray, y: np.ndarray,
                feature_cols: list, feature_version: str) -> dict:
    name = config["name"]
    log.info(f"Stage 3 | Training {name}...")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(
        config["pipeline"],
        config["param_grid"],
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
        verbose=0,
    )

    with mlflow.start_run(run_name=name) as run:
        gs.fit(X, y)
        best = gs.best_estimator_

        y_pred = best.predict(X)
        f1     = f1_score(y, y_pred, average="macro")
        acc    = accuracy_score(y, y_pred)
        cv_f1  = gs.best_score_

        # Log params
        mlflow.log_param("model_type",       name)
        mlflow.log_param("feature_version",  feature_version)
        mlflow.log_param("n_samples",        len(X))
        mlflow.log_param("n_features",       X.shape[1])
        mlflow.log_param("cv_folds",         5)
        for k, v in gs.best_params_.items():
            mlflow.log_param(k.replace("model__", ""), str(v))

        # Log metrics
        mlflow.log_metric("cv_f1_macro",    cv_f1)
        mlflow.log_metric("train_f1_macro", f1)
        mlflow.log_metric("train_accuracy", acc)

        # Per-class F1
        per_class = f1_score(y, y_pred, average=None)
        for i, v in enumerate(per_class):
            mlflow.log_metric(f"f1_{LABEL_MAP[i].replace(' ', '_')}", v)

        # Classification report as artifact
        report = classification_report(
            y, y_pred, target_names=[LABEL_MAP[i] for i in range(3)]
        )
        report_path = os.path.join(PROJECT_ROOT, "models", f"report_{name}.txt")
        with open(report_path, "w") as f:
            f.write(f"Model: {name}\n")
            f.write(f"Best params: {gs.best_params_}\n\n")
            f.write(report)
        mlflow.log_artifact(report_path)

        # Confusion matrix
        log_confusion_matrix(y, y_pred, [LABEL_MAP[i] for i in range(3)], name)

        # Feature importance (RF and XGB only)
        if hasattr(best.named_steps["model"], "feature_importances_"):
            imp = best.named_steps["model"].feature_importances_
            top_idx  = np.argsort(imp)[::-1][:15]
            top_feat = np.array(feature_cols)[top_idx]
            top_imp  = imp[top_idx]
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.barh(top_feat[::-1], top_imp[::-1], color="#4C72B0")
            ax.set_xlabel("Importance")
            ax.set_title(f"Feature Importance — {name}", fontsize=10)
            plt.tight_layout()
            fi_path = os.path.join(PROJECT_ROOT, "models", f"feature_imp_{name}.png")
            plt.savefig(fi_path, dpi=100)
            plt.close()
            mlflow.log_artifact(fi_path)

        # Log model
        mlflow.sklearn.log_model(
                                best,
                                name="model",
                                skops_trusted_types=[
                                    "xgboost.core.Booster",
                                    "xgboost.sklearn.XGBClassifier",
                                    "sklearn.pipeline.Pipeline",
                                    "sklearn.preprocessing._data.StandardScaler",
                                    "sklearn.ensemble._forest.RandomForestClassifier",
                                    "sklearn.tree._classes.DecisionTreeClassifier",
                                    "sklearn.tree._tree.Tree",
                                    "sklearn.svm._classes.SVC",
                                    "numpy.ndarray",
                                ],
                            )

        run_id = run.info.run_id
        log.info(f"Stage 3 | {name} — CV F1: {cv_f1:.4f} | Train F1: {f1:.4f} | run_id: {run_id[:8]}")

    return {
        "name":        name,
        "run_id":      run_id,
        "cv_f1":       cv_f1,
        "train_f1":    f1,
        "train_acc":   acc,
        "best_params": gs.best_params_,
        "pipeline":    best,
    }


# ── Pipeline entry point ──────────────────────────────────────────────────────

def run(feat_df: pd.DataFrame = None, feature_version: str = "latest") -> list:
    setup_mlflow()

    if feat_df is None:
        from pipeline.features import load_latest_features
        feat_df, manifest = load_latest_features()
        feature_version = manifest["version"]

    # Keep the hold-out set away from training and hyperparameter search
    from pipeline.features import split_holdout
    train_df, holdout_df = split_holdout(feat_df)
    log.info(f"Stage 3 | {len(train_df)} cuts for training, {len(holdout_df)} held out for Stage 4")

    feature_cols = [c for c in train_df.columns if c != "wear_class"]
    X = train_df[feature_cols].values.astype(float)
    y = train_df["wear_class"].values.astype(int)

    log.info(f"Stage 3 | Training {len(get_model_configs())} models on {X.shape[0]} x {X.shape[1]} feature matrix")

    results = []
    for config in get_model_configs():
        result = train_model(config, X, y, feature_cols, feature_version)
        results.append(result)

    # Summary
    best = max(results, key=lambda r: r["cv_f1"])
    log.info(f"\nStage 3 | Best model: {best['name']} (CV F1: {best['cv_f1']:.4f})")

    summary_path = os.path.join(PROJECT_ROOT, "models", "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump([{k: v for k, v in r.items() if k != "pipeline"} for r in results], f, indent=2)

    return results


if __name__ == "__main__":
    results = run()
    print("\n--- Training Summary ---")
    for r in sorted(results, key=lambda x: x["cv_f1"], reverse=True):
        print(f"  {r['name']:20s}  CV F1: {r['cv_f1']:.4f}  Train Acc: {r['train_acc']:.4f}")
