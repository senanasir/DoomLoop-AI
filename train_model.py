"""
DoomLoop — Behavioral ML Model Trainer (`train_model.py`)
---------------------------------------------------------
Generates realistic synthetic scroll-session data (10-scroll sliding windows)
comparing mindful/normal browsing against rapid dopamine-seeking doomscrolling,
and optionally merges user-recorded sessions from `real_scroll_data.csv` for
weighted hybrid training.

Trains both a Scikit-Learn RandomForestClassifier and an IsolationForest
anomaly detector and saves the unified inference bundle to `model.joblib`.

Privacy guarantee: Only timing, burst rate, and session duration are modeled —
zero text, keystrokes, URLs, or personal data.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

WINDOW_SIZE = 10
RANDOM_SEED = 42
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
REAL_DATA_PATH = BASE_DIR / "real_scroll_data.csv"

FEATURE_COLUMNS: List[str] = [
    "avg_dwell_time",
    "std_dwell_time",
    "scroll_burst_rate",
    "session_duration",
]
CSV_COLUMNS: List[str] = FEATURE_COLUMNS + ["label"]


def extract_window_features(
    dwell_intervals: np.ndarray,
    session_duration_min: float,
) -> Dict[str, float]:
    """Compute the 10-scroll sliding window behavioral feature vector."""
    intervals = np.asarray(dwell_intervals, dtype=float)
    window_span_sec = float(np.sum(intervals))
    window_span_min = max(window_span_sec / 60.0, 1e-3)
    burst_count = int(np.sum(intervals < 1.5))

    return {
        "avg_dwell_time": float(np.mean(intervals)),
        "std_dwell_time": float(np.std(intervals)),
        "scroll_burst_rate": float(burst_count / window_span_min),
        "session_duration": float(max(0.05, session_duration_min)),
    }


def _simulate_normal_window(rng: np.random.Generator) -> Dict[str, float]:
    """Simulate one 10-scroll window of normal, intentional browsing."""
    archetype = rng.choice(
        ["article_reading", "casual_browsing", "quick_navigation"],
        p=[0.40, 0.35, 0.25],
    )

    if archetype == "article_reading":
        intervals = rng.lognormal(mean=np.log(11.0), sigma=0.68, size=WINDOW_SIZE)
        intervals = np.clip(intervals, 1.5, 65.0)
        num_adjust = rng.integers(0, 3)
        if num_adjust > 0:
            idx = rng.choice(WINDOW_SIZE, size=num_adjust, replace=False)
            intervals[idx] = rng.uniform(1.0, 3.0, size=num_adjust)
        session_dur = rng.uniform(1.5, 45.0)

    elif archetype == "casual_browsing":
        intervals = rng.gamma(shape=2.0, scale=3.8, size=WINDOW_SIZE)
        intervals = np.clip(intervals, 0.9, 38.0)
        session_dur = rng.uniform(0.5, 25.0)

    else:
        intervals = rng.lognormal(mean=np.log(2.5), sigma=0.55, size=WINDOW_SIZE)
        intervals = np.clip(intervals, 0.7, 14.0)
        stop_idx = rng.choice(WINDOW_SIZE, size=rng.integers(1, 4), replace=False)
        intervals[stop_idx] = rng.uniform(4.5, 15.0, size=len(stop_idx))
        session_dur = rng.uniform(0.3, 4.0)

    return extract_window_features(intervals, session_dur)


def _simulate_doomscroll_window(rng: np.random.Generator) -> Dict[str, float]:
    """Simulate one 10-scroll window of rapid dopamine-seeking doomscrolling."""
    archetype = rng.choice(
        ["rapid_flick", "autopilot_trance", "late_night_binge"],
        p=[0.40, 0.35, 0.25],
    )

    if archetype == "rapid_flick":
        intervals = rng.lognormal(mean=np.log(1.45), sigma=0.45, size=WINDOW_SIZE)
        intervals = np.clip(intervals, 0.45, 5.0)
        session_dur = rng.uniform(4.0, 75.0)

    elif archetype == "autopilot_trance":
        base = rng.uniform(2.0, 4.0)
        intervals = rng.normal(loc=base, scale=rng.uniform(0.4, 1.0), size=WINDOW_SIZE)
        skip_idx = rng.choice(WINDOW_SIZE, size=rng.integers(2, 5), replace=False)
        intervals[skip_idx] = rng.uniform(0.6, 1.45, size=len(skip_idx))
        if rng.random() < 0.35:
            hook_idx = rng.integers(0, WINDOW_SIZE)
            intervals[hook_idx] = rng.uniform(5.5, 9.5)
        intervals = np.clip(intervals, 0.5, 10.0)
        session_dur = rng.uniform(7.0, 110.0)

    else:
        intervals = rng.gamma(shape=2.3, scale=1.0, size=WINDOW_SIZE)
        intervals = np.clip(intervals, 0.5, 6.5)
        session_dur = rng.uniform(12.0, 120.0)

    return extract_window_features(intervals, session_dur)


def generate_behavioral_dataset(
    n_samples_per_class: int = 2500, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Generate a balanced synthetic dataset of normal vs. doomscrolling windows."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float]] = []

    for _ in range(n_samples_per_class):
        feat = _simulate_normal_window(rng)
        feat["label"] = 0
        rows.append(feat)

    for _ in range(n_samples_per_class):
        feat = _simulate_doomscroll_window(rng)
        feat["label"] = 1
        rows.append(feat)

    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_real_scroll_data(csv_path: Path = REAL_DATA_PATH) -> pd.DataFrame:
    """Load and validate user-recorded scroll sessions from CSV if present."""
    if not csv_path.exists():
        return pd.DataFrame(columns=CSV_COLUMNS)

    df = pd.read_csv(csv_path)
    missing = [col for col in CSV_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"real_scroll_data.csv is missing required columns: {missing}")

    df = df[CSV_COLUMNS].copy()
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna().reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)
    return df


def train_and_save_model(
    model_path: Path = MODEL_PATH,
    real_data_path: Path = REAL_DATA_PATH,
    use_real_data: bool = True,
    real_weight: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Train RandomForest + IsolationForest models on baseline synthetic data,
    optionally combined with higher-weighted real user sessions from CSV,
    and persist the bundle to `model.joblib`.
    """
    print("[DoomLoop] Generating baseline synthetic behavioral dataset...")
    df_synth = generate_behavioral_dataset(n_samples_per_class=2500, seed=RANDOM_SEED)
    df_synth["sample_weight"] = 1.0
    df_synth["is_real"] = False

    df_real = load_real_scroll_data(real_data_path) if use_real_data else pd.DataFrame(columns=CSV_COLUMNS)
    real_rows = int(len(df_real))

    if real_rows > 0:
        # Give real user rows higher weight so personal browsing habits adapt the boundary
        effective_real_weight = (
            float(real_weight)
            if real_weight is not None
            else float(np.clip((len(df_synth) * 0.20) / max(real_rows, 1), 5.0, 25.0))
        )
        df_real = df_real.copy()
        df_real["sample_weight"] = effective_real_weight
        df_real["is_real"] = True
        df_all = pd.concat([df_synth, df_real], ignore_index=True)
        training_mode = "hybrid"
        print(
            f"[DoomLoop] Hybrid training enabled: {len(df_synth)} synthetic rows + "
            f"{real_rows} real user rows (real weight = {effective_real_weight:.1f}x)."
        )
    else:
        effective_real_weight = 0.0
        df_all = df_synth
        training_mode = "synthetic_only"
        print(f"[DoomLoop] Standalone synthetic training: {len(df_synth)} rows.")

    df_all = df_all.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    X = df_all[FEATURE_COLUMNS]
    y = df_all["label"]
    weights = df_all["sample_weight"].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
        X, y, weights, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )

    # 1. Supervised classifier: RandomForestClassifier with higher weight on real user data
    rf_model = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=3,
        random_state=RANDOM_SEED,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train, sample_weight=w_train)

    y_pred = rf_model.predict(X_test)
    y_prob = rf_model.predict_proba(X_test)[:, 1]

    # 2. Unsupervised anomaly detector: IsolationForest trained on normal behavior
    normal_mask = (y_train == 0).to_numpy()
    X_train_normal = X_train[normal_mask]
    w_train_normal = w_train[normal_mask]

    iso_scaler = StandardScaler()
    X_train_normal_scaled = iso_scaler.fit_transform(X_train_normal)

    iso_model = IsolationForest(
        n_estimators=250,
        contamination=0.05,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    iso_model.fit(X_train_normal_scaled, sample_weight=w_train_normal)

    # Calibrate IsolationForest decision_function into [0, 1] risk bounds
    train_scaled_all = iso_scaler.transform(X_train)
    train_iso_scores = iso_model.decision_function(train_scaled_all)
    iso_lower = float(np.percentile(train_iso_scores[y_train == 1], 10))
    iso_upper = float(np.percentile(train_iso_scores[y_train == 0], 90))
    if iso_upper <= iso_lower:
        iso_lower, iso_upper = -0.25, 0.25

    test_scaled = iso_scaler.transform(X_test)
    test_iso_raw = iso_model.decision_function(test_scaled)
    test_iso_pred = (iso_model.predict(test_scaled) == -1).astype(int)
    test_iso_risk = np.clip((iso_upper - test_iso_raw) / (iso_upper - iso_lower), 0.0, 1.0)

    combined_risk = (0.75 * y_prob + 0.25 * test_iso_risk) * 100.0
    combined_pred = ((y_prob >= 0.60) | (combined_risk >= 65.0)).astype(int)

    real_accuracy: Optional[float] = None
    if real_rows > 0:
        real_pred = rf_model.predict(df_real[FEATURE_COLUMNS])
        real_accuracy = float(accuracy_score(df_real["label"], real_pred))

    metrics: Dict[str, Any] = {
        "training_mode": training_mode,
        "synthetic_rows": int(len(df_synth)),
        "real_rows": real_rows,
        "total_rows": int(len(df_all)),
        "real_sample_weight": round(effective_real_weight, 2),
        "rf_accuracy": float(accuracy_score(y_test, y_pred)),
        "rf_precision": float(precision_score(y_test, y_pred)),
        "rf_recall": float(recall_score(y_test, y_pred)),
        "rf_f1": float(f1_score(y_test, y_pred)),
        "rf_roc_auc": float(roc_auc_score(y_test, y_prob)),
        "real_accuracy": real_accuracy,
        "iso_anomaly_rate_on_doomscroll": float(np.mean(test_iso_pred[y_test == 1])),
        "iso_false_alarm_on_normal": float(np.mean(test_iso_pred[y_test == 0])),
        "ensemble_accuracy": float(accuracy_score(y_test, combined_pred)),
        "ensemble_f1": float(f1_score(y_test, combined_pred)),
        "confusion_matrix": confusion_matrix(y_test, combined_pred).tolist(),
        "feature_importances": {
            col: float(imp) for col, imp in zip(FEATURE_COLUMNS, rf_model.feature_importances_)
        },
    }

    print("\n=== DoomLoop Model Evaluation (Held-out Test Set) ===")
    print(f"Training Mode : {training_mode} ({metrics['total_rows']} total rows)")
    print(f"RandomForest Accuracy : {metrics['rf_accuracy']:.4f}")
    print(f"RandomForest Precision: {metrics['rf_precision']:.4f}")
    print(f"RandomForest Recall   : {metrics['rf_recall']:.4f}")
    print(f"RandomForest F1       : {metrics['rf_f1']:.4f}")
    print(f"RandomForest ROC-AUC  : {metrics['rf_roc_auc']:.4f}")
    if real_accuracy is not None:
        print(f"Real User Data Fit Acc: {real_accuracy:.4f} ({real_rows} real rows)")
    print(
        f"IsolationForest       : {metrics['iso_anomaly_rate_on_doomscroll']:.1%} doomscroll flagged, "
        f"{metrics['iso_false_alarm_on_normal']:.1%} normal flagged"
    )
    print(f"Combined Ensemble Acc : {metrics['ensemble_accuracy']:.4f} (F1: {metrics['ensemble_f1']:.4f})")
    print("\nClassification Report (RandomForest):")
    print(classification_report(y_test, y_pred, target_names=["Normal Browsing", "Doomscrolling"]))

    print("Top Behavioral Feature Importances:")
    for feat_name, imp in sorted(metrics["feature_importances"].items(), key=lambda x: x[1], reverse=True):
        print(f"  - {feat_name:<20}: {imp:.4f}")

    bundle: Dict[str, Any] = {
        "rf_model": rf_model,
        "iso_model": iso_model,
        "iso_scaler": iso_scaler,
        "iso_lower": iso_lower,
        "iso_upper": iso_upper,
        "feature_columns": FEATURE_COLUMNS,
        "window_size": WINDOW_SIZE,
        "risk_threshold": 65.0,
        "rf_prob_threshold": 0.60,
        "metrics": metrics,
    }

    joblib.dump(bundle, model_path)
    print(f"\n[DoomLoop] Saved model bundle to: {model_path}")
    return bundle, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DoomLoop scroll-detection ML model.")
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Ignore real_scroll_data.csv and train strictly on baseline synthetic data.",
    )
    args = parser.parse_args()
    train_and_save_model(use_real_data=not args.synthetic_only)


if __name__ == "__main__":
    main()
