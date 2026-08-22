"""
Stage 1 — Data Ingestion and Validation

Generates synthetic CNC sensor batches and validates them against
a defined schema before allowing them into the pipeline.
Rejects batches that fail null checks, range checks, or schema checks.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR      = os.path.join(PROJECT_ROOT, "data", "raw")

SENSOR_COLS = ["spindle_load", "feed_rate", "vibration_g", "acoustic_mv", "temperature"]

SCHEMA = {
    "spindle_load": {"min": 5.0,   "max": 105.0,  "dtype": float},
    "feed_rate":    {"min": 100.0, "max": 500.0,  "dtype": float},
    "vibration_g":  {"min": 0.0,   "max": 15.0,   "dtype": float},
    "acoustic_mv":  {"min": 0.0,   "max": 20.0,   "dtype": float},
    "temperature":  {"min": 10.0,  "max": 120.0,  "dtype": float},
    "wear_class":   {"min": 0,     "max": 2,      "dtype": int},
}

MAX_NULL_RATE   = 0.02   # 2% nulls allowed per column
MIN_ROWS        = 50     # minimum rows per batch


# ── Synthetic data generator ──────────────────────────────────────────────────

def generate_batch(n_cuts: int = 80, seed: int = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for cut_id in range(n_cuts):
        wear = cut_id // max(1, n_cuts // 3)
        wear = min(wear, 2)
        n = 200
        t = np.linspace(0, 2, n)
        base  = {0: (42, 0.8, 1.2, 38, 320), 1: (55, 1.4, 1.9, 47, 305), 2: (71, 2.6, 3.4, 61, 285)}
        noise = {0: 0.5, 1: 0.8, 2: 1.5}
        b, ns = base[wear], noise[wear]
        for i in range(n):
            rows.append({
                "cut_id":       cut_id,
                "time_s":       round(t[i], 4),
                "spindle_load": round(float(np.clip(b[0] + ns * rng.standard_normal() + 2 * np.sin(6 * np.pi * t[i]), 5, 105)), 2),
                "feed_rate":    round(float(np.clip(b[4] + ns * 2 * rng.standard_normal(), 100, 500)), 2),
                "vibration_g":  round(float(np.clip(b[1] + ns * 0.15 * abs(rng.standard_normal()), 0, 15)), 4),
                "acoustic_mv":  round(float(np.clip(b[2] + ns * 0.2 * abs(rng.standard_normal()), 0, 20)), 4),
                "temperature":  round(float(np.clip(b[3] + ns * 0.4 * rng.standard_normal() + 0.5 * t[i] * wear, 10, 120)), 2),
                "wear_class":   wear,
            })
    return pd.DataFrame(rows)


# ── Validation ─────────────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    passed: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def fail(self, msg: str):
        self.passed = False
        self.errors.append(msg)

    def warn(self, msg: str):
        self.warnings.append(msg)


def validate_batch(df: pd.DataFrame) -> ValidationResult:
    result = ValidationResult()

    # Row count
    if len(df) < MIN_ROWS:
        result.fail(f"Batch too small: {len(df)} rows (minimum {MIN_ROWS})")

    # Required columns
    required = set(SENSOR_COLS + ["wear_class", "cut_id"])
    missing  = required - set(df.columns)
    if missing:
        result.fail(f"Missing columns: {missing}")
        return result   # cannot continue without required cols

    # Null rates
    for col in SENSOR_COLS + ["wear_class"]:
        null_rate = df[col].isnull().mean()
        if null_rate > MAX_NULL_RATE:
            result.fail(f"Column '{col}' null rate {null_rate:.1%} exceeds {MAX_NULL_RATE:.1%}")
        elif null_rate > 0:
            result.warn(f"Column '{col}' has {null_rate:.1%} nulls")

    # Range checks
    for col, spec in SCHEMA.items():
        if col not in df.columns:
            continue
        out_of_range = ((df[col] < spec["min"]) | (df[col] > spec["max"])).sum()
        pct = out_of_range / len(df)
        if pct > 0.05:
            result.fail(f"Column '{col}': {out_of_range} values ({pct:.1%}) out of range [{spec['min']}, {spec['max']}]")
        elif out_of_range > 0:
            result.warn(f"Column '{col}': {out_of_range} values slightly out of range")

    # Class distribution
    class_counts = df["wear_class"].value_counts().to_dict()
    result.stats["class_distribution"] = class_counts
    if len(class_counts) < 3:
        result.warn(f"Fewer than 3 wear classes present: {class_counts}")

    # Summary stats
    result.stats["n_rows"]   = len(df)
    result.stats["n_cuts"]   = df["cut_id"].nunique()
    result.stats["col_means"] = df[SENSOR_COLS].mean().round(3).to_dict()

    return result


# ── Pipeline entry point ──────────────────────────────────────────────────────

def run(n_cuts: int = 80, seed: int = 42, batch_tag: str = None) -> Tuple[pd.DataFrame, ValidationResult]:
    os.makedirs(RAW_DIR, exist_ok=True)

    log.info("Stage 1 | Generating sensor batch...")
    df = generate_batch(n_cuts=n_cuts, seed=seed)
    log.info(f"         Generated {len(df):,} rows across {df['cut_id'].nunique()} cuts")

    log.info("Stage 1 | Validating batch...")
    result = validate_batch(df)

    if result.errors:
        for err in result.errors:
            log.error(f"         FAIL: {err}")
    if result.warnings:
        for w in result.warnings:
            log.warning(f"         WARN: {w}")

    if not result.passed:
        log.error("Stage 1 | Validation FAILED — batch rejected")
        return df, result

    # Save validated batch
    tag      = batch_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RAW_DIR, f"batch_{tag}.parquet")
    df.to_parquet(out_path, index=False)

    # Save validation report
    report_path = os.path.join(RAW_DIR, f"validation_{tag}.json")
    with open(report_path, "w") as f:
        json.dump({
            "passed":   result.passed,
            "errors":   result.errors,
            "warnings": result.warnings,
            "stats":    result.stats,
            "tag":      tag,
        }, f, indent=2)

    log.info(f"Stage 1 | Passed — saved to {out_path}")
    return df, result


if __name__ == "__main__":
    df, result = run()
    print(f"\nValidation passed: {result.passed}")
    print(f"Rows: {result.stats.get('n_rows')}  Cuts: {result.stats.get('n_cuts')}")
    print(f"Class distribution: {result.stats.get('class_distribution')}")
