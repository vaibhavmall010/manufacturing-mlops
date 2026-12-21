"""
tests/test_pipeline.py

Pytest test suite for the full MLOps pipeline.
Covers data validation, feature extraction, model training,
drift detection, and API schema validation.

Run:  pytest tests/ -v
"""

import os
import sys
import json
import pytest
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def raw_df():
    from pipeline.ingest import generate_batch
    return generate_batch(n_cuts=30, seed=0)


@pytest.fixture(scope="session")
def feat_df(raw_df):
    from pipeline.features import build_features
    return build_features(raw_df)


# ── Stage 1: Ingestion and validation ────────────────────────────────────────

class TestIngestion:
    def test_generate_batch_shape(self, raw_df):
        assert len(raw_df) > 0
        assert "wear_class" in raw_df.columns
        assert "cut_id" in raw_df.columns

    def test_generate_batch_sensor_columns(self, raw_df):
        expected = ["spindle_load", "feed_rate", "vibration_g", "acoustic_mv", "temperature"]
        for col in expected:
            assert col in raw_df.columns, f"Missing column: {col}"

    def test_generate_batch_classes(self, raw_df):
        classes = raw_df["wear_class"].unique()
        assert set(classes) == {0, 1, 2}, f"Expected 3 classes, got {classes}"

    def test_generate_batch_value_ranges(self, raw_df):
        assert raw_df["spindle_load"].between(5, 105).all()
        assert raw_df["feed_rate"].between(100, 500).all()
        assert raw_df["vibration_g"].between(0, 15).all()
        assert raw_df["temperature"].between(10, 120).all()

    def test_validation_passes_good_data(self, raw_df):
        from pipeline.ingest import validate_batch
        result = validate_batch(raw_df)
        assert result.passed, f"Validation failed: {result.errors}"

    def test_validation_fails_missing_columns(self):
        from pipeline.ingest import validate_batch
        bad_df = pd.DataFrame({"some_col": [1, 2, 3]})
        result = validate_batch(bad_df)
        assert not result.passed

    def test_validation_fails_small_batch(self):
        from pipeline.ingest import validate_batch
        from pipeline.ingest import generate_batch
        tiny = generate_batch(n_cuts=1, seed=0).head(10)
        result = validate_batch(tiny)
        assert not result.passed

    def test_validation_fails_out_of_range(self, raw_df):
        from pipeline.ingest import validate_batch
        bad_df = raw_df.copy()
        bad_df["spindle_load"] = 9999   # way out of range
        result = validate_batch(bad_df)
        assert not result.passed


# ── Stage 2: Feature engineering ─────────────────────────────────────────────

class TestFeatures:
    def test_feature_matrix_shape(self, raw_df, feat_df):
        n_cuts = raw_df["cut_id"].nunique()
        assert len(feat_df) == n_cuts

    def test_feature_columns_present(self, feat_df):
        assert "wear_class" in feat_df.columns
        assert "rolling_vib_rms" in feat_df.columns
        assert "rolling_ae_rms" in feat_df.columns

    def test_time_domain_features_present(self, feat_df):
        for sensor in ["spindle_load", "vibration_g", "acoustic_mv"]:
            for stat in ["mean", "std", "rms", "kurt", "skew"]:
                col = f"{sensor}_{stat}"
                assert col in feat_df.columns, f"Missing feature: {col}"

    def test_freq_domain_features_present(self, feat_df):
        for sensor in ["vibration_g", "acoustic_mv"]:
            assert f"{sensor}_dom_freq" in feat_df.columns
            assert f"{sensor}_centroid" in feat_df.columns

    def test_no_nan_in_features(self, feat_df):
        feature_cols = [c for c in feat_df.columns if c != "wear_class"]
        nan_counts = feat_df[feature_cols].isnull().sum()
        cols_with_nan = nan_counts[nan_counts > 0].index.tolist()
        assert len(cols_with_nan) == 0, f"NaN found in: {cols_with_nan}"

    def test_feature_count(self, feat_df):
        feature_cols = [c for c in feat_df.columns if c != "wear_class"]
        assert len(feature_cols) >= 60, f"Expected at least 60 features, got {len(feature_cols)}"

    def test_wear_classes_balanced(self, feat_df):
        dist = feat_df["wear_class"].value_counts()
        assert len(dist) == 3, "Expected 3 wear classes in feature matrix"


# ── Stage 3: Model training ───────────────────────────────────────────────────

class TestTraining:
    def test_model_trains_without_error(self, feat_df):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline

        feature_cols = [c for c in feat_df.columns if c != "wear_class"]
        X = feat_df[feature_cols].values
        y = feat_df["wear_class"].values

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=10, random_state=0)),
        ])
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert len(preds) == len(y)

    def test_model_predicts_all_classes(self, feat_df):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        from sklearn.metrics import f1_score

        feature_cols = [c for c in feat_df.columns if c != "wear_class"]
        X = feat_df[feature_cols].values
        y = feat_df["wear_class"].values

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=50, random_state=0)),
        ])
        pipe.fit(X, y)
        preds = pipe.predict(X)
        f1 = f1_score(y, preds, average="macro")
        assert f1 > 0.70, f"Expected F1 > 0.70, got {f1:.4f}"
        assert set(preds) == {0, 1, 2}, "Model should predict all 3 classes"


# ── Stage 6: Drift monitoring ─────────────────────────────────────────────────

class TestDriftMonitoring:
    def test_psi_zero_for_identical_distributions(self):
        from pipeline.monitor import compute_psi
        data = np.random.default_rng(0).normal(0, 1, 500)
        psi = compute_psi(data, data.copy())
        assert psi < 0.01, f"PSI should be near 0 for identical data, got {psi}"

    def test_psi_high_for_shifted_distribution(self):
        from pipeline.monitor import compute_psi
        ref = np.random.default_rng(0).normal(0, 1, 500)
        cur = np.random.default_rng(1).normal(5, 1, 500)   # large shift
        psi = compute_psi(ref, cur)
        assert psi > 0.20, f"PSI should be high for shifted distribution, got {psi}"

    def test_ks_detects_drift(self):
        from pipeline.monitor import compute_ks
        ref = np.random.default_rng(0).normal(0, 1, 500)
        cur = np.random.default_rng(1).normal(3, 1, 500)
        stat, p_val = compute_ks(ref, cur)
        assert p_val < 0.05, f"KS should detect drift (p={p_val})"

    def test_ks_no_drift_same_distribution(self):
        from pipeline.monitor import compute_ks
        rng = np.random.default_rng(0)
        ref = rng.normal(0, 1, 500)
        cur = rng.normal(0, 1, 500)
        stat, p_val = compute_ks(ref, cur)
        assert p_val > 0.01, f"KS should not flag same distribution as drift (p={p_val})"

    def test_drift_report_structure(self, feat_df):
        from pipeline.monitor import compute_feature_drift
        feature_cols = [c for c in feat_df.columns if c != "wear_class"]
        drift_df = compute_feature_drift(feat_df, feat_df, feature_cols)
        assert "feature" in drift_df.columns
        assert "psi" in drift_df.columns
        assert "drift_flag" in drift_df.columns
        assert len(drift_df) == len(feature_cols)


# ── API schema validation ─────────────────────────────────────────────────────

class TestAPISchemas:
    def test_sensor_features_schema_valid(self):
        from pipeline.serve import SensorFeatures
        req = SensorFeatures(features=[1.0, 2.0, 3.0], cut_id="test_001")
        assert req.features == [1.0, 2.0, 3.0]
        assert req.cut_id == "test_001"

    def test_sensor_features_schema_no_cut_id(self):
        from pipeline.serve import SensorFeatures
        req = SensorFeatures(features=[0.5] * 67)
        assert req.cut_id is None

    def test_batch_features_schema(self):
        from pipeline.serve import BatchFeatures, SensorFeatures
        batch = BatchFeatures(cuts=[
            SensorFeatures(features=[1.0, 2.0], cut_id="a"),
            SensorFeatures(features=[3.0, 4.0], cut_id="b"),
        ])
        assert len(batch.cuts) == 2


# ── Feature versioning, hold-out split and quality gate ──────────────────────

class TestVersioningAndGate:
    def test_feature_hash_changes_with_values(self, feat_df):
        from pipeline.features import feature_hash
        changed = feat_df.copy()
        col = [c for c in changed.columns if c != "wear_class"][0]
        changed.iloc[0, changed.columns.get_loc(col)] += 1.0
        assert feature_hash(feat_df) == feature_hash(feat_df.copy())
        assert feature_hash(feat_df) != feature_hash(changed)

    def test_feature_count_is_68(self, feat_df):
        feature_cols = [c for c in feat_df.columns if c != "wear_class"]
        assert len(feature_cols) == 68

    def test_holdout_split_is_disjoint_and_stratified(self, feat_df):
        from pipeline.features import split_holdout
        train_df, hold_df = split_holdout(feat_df)
        assert set(train_df.index).isdisjoint(hold_df.index)
        assert len(train_df) + len(hold_df) == len(feat_df)
        assert set(hold_df["wear_class"]) == set(feat_df["wear_class"])
        # deterministic: same split every time
        assert list(split_holdout(feat_df)[1].index) == list(hold_df.index)

    @staticmethod
    def _fake_run(cv_f1):
        from types import SimpleNamespace
        return SimpleNamespace(
            info=SimpleNamespace(run_id="abcdef123456"),
            data=SimpleNamespace(metrics={"cv_f1_macro": cv_f1},
                                 tags={"mlflow.runName": "fake"}),
        )

    def test_quality_gate_rejects_low_f1(self):
        from pipeline.evaluate import quality_gate, F1_GATE
        assert quality_gate(self._fake_run(F1_GATE - 0.01)) is False
        assert quality_gate(self._fake_run(F1_GATE)) is True

    def test_failed_gate_does_not_register(self, monkeypatch):
        import pipeline.evaluate as ev
        registered = []
        monkeypatch.setattr(ev, "setup_mlflow", lambda: None)
        monkeypatch.setattr(ev, "get_best_run", lambda: self._fake_run(0.5))
        monkeypatch.setattr(ev, "register_model", lambda *a, **k: registered.append(1) or "1")
        assert ev.run() is None
        assert registered == []

    def test_staging_validation_fails_closed(self, feat_df, monkeypatch):
        import pipeline.evaluate as ev

        def broken_load(uri):
            raise RuntimeError("registry unavailable")
        monkeypatch.setattr(ev.mlflow.sklearn, "load_model", broken_load)
        assert ev.validate_staging("abcdef123456", feat_df) is False
