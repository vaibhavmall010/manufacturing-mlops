"""
Stage 2 — Feature Engineering and Feature Store

Extracts time-domain, frequency-domain, and cross-operation features
from raw sensor time-series. Saves versioned feature sets to parquet
so every training run knows exactly which features were used.
"""

import os
import logging
import hashlib
import json
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.stats import kurtosis, skew
from scipy.fft import rfft, rfftfreq

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR       = os.path.join(PROJECT_ROOT, "data", "raw")
FEATURE_STORE = os.path.join(PROJECT_ROOT, "data", "feature_store")

SENSOR_COLS = ["spindle_load", "feed_rate", "vibration_g", "acoustic_mv", "temperature"]
FS          = 100.0   # assumed sampling rate (Hz)


# ── Time-domain features ──────────────────────────────────────────────────────

def time_features(signal: np.ndarray, prefix: str) -> dict:
    rms = np.sqrt(np.mean(signal ** 2))
    return {
        f"{prefix}_mean": float(np.mean(signal)),
        f"{prefix}_std":  float(np.std(signal)),
        f"{prefix}_min":  float(np.min(signal)),
        f"{prefix}_max":  float(np.max(signal)),
        f"{prefix}_rms":  float(rms),
        f"{prefix}_kurt": float(kurtosis(signal)),
        f"{prefix}_skew": float(skew(signal)),
        f"{prefix}_p2p":  float(np.ptp(signal)),
    }


# ── Frequency-domain features ─────────────────────────────────────────────────

def freq_features(signal: np.ndarray, fs: float, prefix: str) -> dict:
    n      = len(signal)
    freqs  = rfftfreq(n, d=1.0 / fs)
    mags   = np.abs(rfft(signal)) / n
    dom    = np.argmax(mags[1:]) + 1
    top3   = np.sort(mags)[::-1][:3]
    return {
        f"{prefix}_dom_freq":  float(freqs[dom]),
        f"{prefix}_centroid":  float(np.sum(freqs * mags) / (np.sum(mags) + 1e-9)),
        f"{prefix}_mag1":      float(top3[0]),
        f"{prefix}_mag2":      float(top3[1]) if len(top3) > 1 else 0.0,
        f"{prefix}_mag3":      float(top3[2]) if len(top3) > 2 else 0.0,
    }


# ── Per-cut extraction ────────────────────────────────────────────────────────

def extract_cut(cut_df: pd.DataFrame) -> dict:
    feats = {
        "cut_id":     int(cut_df["cut_id"].iloc[0]),
        "wear_class": int(cut_df["wear_class"].iloc[0]),
    }
    for col in SENSOR_COLS:
        sig = cut_df[col].values.astype(float)
        feats.update(time_features(sig, col))
        feats.update(freq_features(sig, FS, col))
    return feats


# ── Full feature matrix ───────────────────────────────────────────────────────

def build_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    rows = [extract_cut(grp) for _, grp in raw_df.groupby("cut_id")]
    feat_df = pd.DataFrame(rows).set_index("cut_id").sort_index()

    # Cross-operation rolling features — tool wear progression proxy
    feat_df["rolling_vib_rms"] = feat_df["vibration_g_rms"].rolling(5, min_periods=1).mean()
    feat_df["rolling_ae_rms"]  = feat_df["acoustic_mv_rms"].rolling(5, min_periods=1).mean()
    feat_df["rolling_load"]    = feat_df["spindle_load_mean"].rolling(5, min_periods=1).mean()

    return feat_df


# ── Feature store ─────────────────────────────────────────────────────────────

def feature_hash(feat_df: pd.DataFrame) -> str:
    """
    Deterministic hash of the feature matrix for versioning.

    Covers column names AND values, so two feature sets with the same columns
    but different data get different versions.
    """
    ordered = feat_df[sorted(feat_df.columns)]
    h = hashlib.sha256()
    h.update(",".join(ordered.columns).encode())
    h.update(pd.util.hash_pandas_object(ordered, index=True).values.tobytes())
    return h.hexdigest()[:8]


HOLDOUT_FRAC = 0.20
HOLDOUT_SEED = 42


def split_holdout(feat_df: pd.DataFrame, frac: float = HOLDOUT_FRAC,
                  seed: int = HOLDOUT_SEED) -> tuple:
    """
    Fixed, stratified train / hold-out split of the feature matrix.

    Training (including GridSearchCV) only sees the train part; the hold-out
    part is used once, to validate the registered model in Staging before
    promotion. The same seed gives the same split in every stage.
    Returns (train_df, holdout_df).
    """
    from sklearn.model_selection import train_test_split
    train_idx, hold_idx = train_test_split(
        feat_df.index, test_size=frac, random_state=seed,
        stratify=feat_df["wear_class"],
    )
    return feat_df.loc[sorted(train_idx)], feat_df.loc[sorted(hold_idx)]


def save_features(feat_df: pd.DataFrame, tag: str = None) -> str:
    os.makedirs(FEATURE_STORE, exist_ok=True)

    tag     = tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    fhash   = feature_hash(feat_df)
    version = f"{tag}_{fhash}"
    path    = os.path.join(FEATURE_STORE, f"features_{version}.parquet")
    feat_df.to_parquet(path)

    # Save feature manifest
    manifest = {
        "version":       version,
        "tag":           tag,
        "feature_hash":  fhash,
        "n_samples":     len(feat_df),
        "n_features":    len([c for c in feat_df.columns if c != "wear_class"]),
        "feature_cols":  [c for c in feat_df.columns if c != "wear_class"],
        "class_dist":    feat_df["wear_class"].value_counts().to_dict(),
    }
    manifest_path = os.path.join(FEATURE_STORE, f"manifest_{version}.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    log.info(f"Stage 2 | Feature store — saved version {version}")
    log.info(f"         {manifest['n_samples']} samples x {manifest['n_features']} features")
    return path


def load_latest_features() -> tuple:
    """Load most recently saved feature set. Returns (feat_df, manifest)."""
    parquets = sorted([
        f for f in os.listdir(FEATURE_STORE) if f.startswith("features_")
    ])
    if not parquets:
        raise FileNotFoundError("No feature sets found in feature store. Run pipeline first.")

    latest   = parquets[-1]
    version  = latest.replace("features_", "").replace(".parquet", "")
    feat_df  = pd.read_parquet(os.path.join(FEATURE_STORE, latest))

    manifest_path = os.path.join(FEATURE_STORE, f"manifest_{version}.json")
    with open(manifest_path) as f:
        manifest = json.load(f)

    log.info(f"Stage 2 | Loaded feature version {version} ({len(feat_df)} samples)")
    return feat_df, manifest


# ── Pipeline entry point ──────────────────────────────────────────────────────

def run(raw_df: pd.DataFrame = None, tag: str = None) -> tuple:
    if raw_df is None:
        # Load latest raw batch
        batches = sorted([f for f in os.listdir(RAW_DIR) if f.startswith("batch_")])
        if not batches:
            raise FileNotFoundError("No raw batches found. Run ingest.py first.")
        raw_df = pd.read_parquet(os.path.join(RAW_DIR, batches[-1]))
        log.info(f"Stage 2 | Loaded raw batch: {batches[-1]}")

    log.info(f"Stage 2 | Extracting features from {raw_df['cut_id'].nunique()} cuts...")
    feat_df = build_features(raw_df)
    path    = save_features(feat_df, tag=tag)
    return feat_df, path


if __name__ == "__main__":
    feat_df, path = run()
    feature_cols = [c for c in feat_df.columns if c != "wear_class"]
    print(f"\nFeature matrix: {feat_df.shape[0]} samples x {len(feature_cols)} features")
    print(f"Saved to: {path}")
