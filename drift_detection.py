"""
NYC Taxi MLOps — Drift Detection Module
========================================
MLOps Level 2: Automated data drift + target drift detection using Evidently AI.
Compares reference (training) data against live prediction logs.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

REFERENCE_PATH = "data/reference_data.csv"
PRED_LOG_PATH  = "data/prediction_log.jsonl"
REPORT_DIR     = "reports"
REPORT_JSON    = f"{REPORT_DIR}/drift_report.json"
REPORT_HTML    = f"{REPORT_DIR}/drift_report.html"

FEATURE_COLS = [
    "trip_distance", "haversine_dist", "passenger_count",
    "pickup_hour", "pickup_dow", "is_rush_hour",
    "is_weekend", "is_night", "hour_sin", "hour_cos"
]

# ─────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────
def load_reference() -> pd.DataFrame:
    if not os.path.exists(REFERENCE_PATH):
        raise FileNotFoundError(f"Reference data not found: {REFERENCE_PATH}\nRun train_pipeline.py first.")
    df = pd.read_csv(REFERENCE_PATH)
    log.info(f"Reference data loaded: {len(df):,} rows")
    return df


def load_production() -> pd.DataFrame:
    """Load logged predictions as production data."""
    if not os.path.exists(PRED_LOG_PATH):
        log.warning("No production logs found. Generating simulated drift data …")
        return simulate_drifted_data()

    rows = []
    with open(PRED_LOG_PATH) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except:
                pass

    if len(rows) < 10:
        log.warning(f"Only {len(rows)} production rows — augmenting with simulated drift …")
        rows_df = simulate_drifted_data(n=200)
        if rows:
            real_df = pd.DataFrame(rows)
            available = [c for c in FEATURE_COLS if c in real_df.columns]
            if available:
                rows_df = pd.concat([rows_df, real_df[available + ["fare_amount"]].rename(
                    columns={"predicted_fare": "fare_amount"})], ignore_index=True)
        return rows_df

    df = pd.DataFrame(rows)
    # Map feature columns from log
    feature_map = {c: c for c in FEATURE_COLS if c in df.columns}
    if "predicted_fare" in df.columns:
        df["fare_amount"] = df["predicted_fare"]
    df = df[[c for c in FEATURE_COLS + ["fare_amount"] if c in df.columns]]
    log.info(f"Production data loaded: {len(df):,} rows")
    return df


def simulate_drifted_data(n: int = 500) -> pd.DataFrame:
    """Simulate data with realistic drift for demo — peak hours shift, longer distances."""
    rng = np.random.default_rng(99)
    # Drift: more late-night trips, longer distances, more passengers
    # 6*0.02 + 6*0.03 + 6*0.04 + 6*0.07 = 0.12+0.18+0.24+0.42 = 0.96 → normalize
    raw_p = [0.02]*6 + [0.03]*6 + [0.04]*6 + [0.07]*6
    total = sum(raw_p)
    probs = [x/total for x in raw_p]
    pickup_hour   = rng.choice(range(24), n, p=probs)
    pickup_dow    = rng.integers(0, 7, n)
    trip_distance = rng.exponential(scale=4.5, size=n).clip(0.5, 40)  # drifted: longer
    passenger_cnt = rng.integers(1, 7, n)

    from train_model import haversine_distance
    pickup_lat  = rng.uniform(40.63, 40.85, n)
    pickup_lon  = rng.uniform(-74.05, -73.75, n)
    dropoff_lat = rng.uniform(40.63, 40.85, n)
    dropoff_lon = rng.uniform(-74.05, -73.75, n)
    hav_dist    = haversine_distance(pickup_lat, pickup_lon, dropoff_lat, dropoff_lon)

    is_rush  = ((pickup_hour >= 7) & (pickup_hour <= 9) | (pickup_hour >= 17) & (pickup_hour <= 20)).astype(int)
    is_wknd  = (pickup_dow >= 5).astype(int)
    is_night = ((pickup_hour >= 22) | (pickup_hour <= 5)).astype(int)

    fare = (2.50 + trip_distance * 2.1 + rng.normal(0, 1.8, n)).clip(2.5, 200)

    return pd.DataFrame({
        "trip_distance":  trip_distance,
        "haversine_dist": hav_dist,
        "passenger_count": passenger_cnt,
        "pickup_hour":    pickup_hour,
        "pickup_dow":     pickup_dow,
        "is_rush_hour":   is_rush,
        "is_weekend":     is_wknd,
        "is_night":       is_night,
        "hour_sin":       np.sin(2 * np.pi * pickup_hour / 24),
        "hour_cos":       np.cos(2 * np.pi * pickup_hour / 24),
        "fare_amount":    fare,
    })


# ─────────────────────────────────────────────
# Statistical Drift Tests (KS + PSI)
# ─────────────────────────────────────────────
def ks_test(ref: np.ndarray, cur: np.ndarray):
    from scipy.stats import ks_2samp
    stat, p_val = ks_2samp(ref, cur)
    return {"statistic": round(float(stat), 4), "p_value": round(float(p_val), 4), "drifted": p_val < 0.05}


def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Population Stability Index — PSI > 0.2 = significant drift."""
    eps = 1e-6
    mn = min(expected.min(), actual.min())
    mx = max(expected.max(), actual.max())
    bins = np.linspace(mn, mx, buckets + 1)
    e_cnt = np.histogram(expected, bins=bins)[0] / len(expected) + eps
    a_cnt = np.histogram(actual,   bins=bins)[0] / len(actual)   + eps
    psi_val = np.sum((e_cnt - a_cnt) * np.log(e_cnt / a_cnt))
    return round(float(psi_val), 4)


def run_drift_analysis(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict:
    log.info("Running drift analysis …")
    cols = [c for c in FEATURE_COLS + ["fare_amount"] if c in ref_df.columns and c in cur_df.columns]
    results = {}

    for col in cols:
        r = ref_df[col].dropna().values
        c = cur_df[col].dropna().values
        ks  = ks_test(r, c)
        psi_val = psi(r, c)
        results[col] = {
            "ks_statistic": ks["statistic"],
            "ks_p_value":   ks["p_value"],
            "psi":          psi_val,
            "drifted_ks":   ks["drifted"],
            "drifted_psi":  psi_val > 0.2,
            "ref_mean":     round(float(r.mean()), 4),
            "cur_mean":     round(float(c.mean()), 4),
            "mean_shift_pct": round(float(abs(c.mean() - r.mean()) / (abs(r.mean()) + 1e-6) * 100), 2),
        }

    drifted_features = [k for k, v in results.items() if v["drifted_ks"] or v["drifted_psi"]]
    overall = "DRIFT DETECTED" if len(drifted_features) > len(cols) * 0.3 else "STABLE"

    return {
        "status":            overall,
        "drifted_features":  drifted_features,
        "stable_features":   [k for k in cols if k not in drifted_features],
        "drift_ratio":       round(len(drifted_features) / len(cols), 3),
        "feature_results":   results,
        "ref_rows":          len(ref_df),
        "cur_rows":          len(cur_df),
        "checked_at":        datetime.now().isoformat(),
        "recommendation":    _recommendation(overall, drifted_features),
    }


def _recommendation(status: str, drifted: list) -> str:
    if status == "STABLE":
        return "Model performance is stable. Continue monitoring."
    if len(drifted) >= 5:
        return "⚠️ Major drift detected across multiple features. Retrain model immediately."
    if "fare_amount" in drifted:
        return "⚠️ Target drift detected. Model predictions may be unreliable. Schedule retraining."
    if "trip_distance" in drifted:
        return "⚠️ Input feature drift in trip_distance. Monitor closely; consider retraining."
    return f"⚠️ Drift in {len(drifted)} features: {', '.join(drifted[:3])}. Review and consider retraining."


# ─────────────────────────────────────────────
# Evidently Report (optional — if installed)
# ─────────────────────────────────────────────
def run_evidently_report(ref_df: pd.DataFrame, cur_df: pd.DataFrame):
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset, DataQualityPreset, RegressionPreset
        from evidently.metrics import ColumnDriftMetric

        cols = [c for c in FEATURE_COLS + ["fare_amount"] if c in ref_df.columns and c in cur_df.columns]
        ref = ref_df[cols].rename(columns={"fare_amount": "target"})
        cur = cur_df[cols].rename(columns={"fare_amount": "target"})

        report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
        report.run(reference_data=ref, current_data=cur)
        os.makedirs(REPORT_DIR, exist_ok=True)
        report.save_html(REPORT_HTML)
        log.info(f"✅ Evidently HTML report saved → {REPORT_HTML}")
        return True
    except ImportError:
        log.info("Evidently not installed — skipping HTML report (pip install evidently)")
        return False


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    os.makedirs(REPORT_DIR, exist_ok=True)

    try:
        ref_df = load_reference()
    except FileNotFoundError as e:
        log.error(str(e))
        return

    cur_df = load_production()

    # Align columns
    common = [c for c in FEATURE_COLS + ["fare_amount"] if c in ref_df.columns and c in cur_df.columns]
    ref_df = ref_df[common]
    cur_df = cur_df[common]

    report = run_drift_analysis(ref_df, cur_df)

    # Save JSON report (handle numpy types)
    def _convert(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.bool_,)): return bool(obj)
        raise TypeError(f"Not serializable: {type(obj)}")
    with open(REPORT_JSON, "w") as f:
        json.dump(report, f, indent=2, default=_convert)
    log.info(f"✅ Drift report saved → {REPORT_JSON}")

    # Try Evidently HTML report
    run_evidently_report(ref_df, cur_df)

    # Print summary
    print("\n" + "="*50)
    print(f"  DRIFT STATUS: {report['status']}")
    print(f"  Drifted features ({len(report['drifted_features'])}): {', '.join(report['drifted_features']) or 'None'}")
    print(f"  Drift ratio: {report['drift_ratio']:.1%}")
    print(f"  Recommendation: {report['recommendation']}")
    print("="*50)
    return report


if __name__ == "__main__":
    main()
