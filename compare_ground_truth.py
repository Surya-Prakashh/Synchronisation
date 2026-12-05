"""
Compare six visual synchronization algorithms against known start offsets.

Place this file in the main Synchronisation folder and run:
    python compare_ground_truth.py

Expected CSV locations:
    results/frame_difference/frame_difference_results.csv
    results/orb/orb_results.csv
    results/farneback/farneback_results.csv
    results/cross_correlation/cross_correlation_results.csv
    results/identifiable_events/event_matching_results.csv
    results/orb_dynamic/orb_dynamic_results.csv

Outputs:
    results/ground_truth_comparison/per_case_offset_errors.csv
    results/ground_truth_comparison/algorithm_summary.csv

This evaluates a single GLOBAL START OFFSET. It does not evaluate internal
drift, dropped-frame alignment, duplicated-frame alignment, or local sync.
"""

from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "ground_truth_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALGORITHMS = {
    "Frame Difference": RESULTS_DIR / "frame_difference" / "frame_difference_results.csv",
    "ORB": RESULTS_DIR / "orb" / "orb_results.csv",
    "Farneback": RESULTS_DIR / "farneback" / "farneback_results.csv",
    "Visual Cross-Correlation": RESULTS_DIR / "cross_correlation" / "cross_correlation_results.csv",
    "Identifiable Events": RESULTS_DIR / "identifiable_events" / "event_matching_results.csv",
    "Dynamic ORB": RESULTS_DIR / "orb_dynamic" / "orb_dynamic_results.csv",
}

# Ground-truth initial start offsets, in seconds, from the synthetic test setup.
GROUND_TRUTH = {
    1: 0.3957522590858123,
    2: 0.6925664534001715,
    3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0, 7: 0.0, 8: 0.0, 9: 0.0, 10: 0.0,
    11: 1.253215,  # 38 frames / original FPS (~30.322)
    12: 0.131917,  # 4 frames / original FPS (~30.322)
    13: 0.0, 14: 0.0, 15: 0.0, 16: 0.0, 17: 0.0, 18: 0.0, 19: 0.0,
    20: 0.0, 21: 0.0, 22: 0.0,
}

SUCCESS_TOLERANCE_MS = 50.0


def norm_name(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def find_case_column(df):
    preferred = [
        "case", "case_name", "case_id", "test_case",
        "video", "video_name", "filename", "file_name", "name"
    ]
    columns = {norm_name(c): c for c in df.columns}
    for key in preferred:
        if key in columns:
            return columns[key]
    for col in df.columns:
        name = norm_name(col)
        if any(token in name for token in ("case", "video", "filename", "file_name")):
            return col
    return None


def find_offset_column(df):
    candidates = []
    for col in df.columns:
        name = norm_name(col)
        # A lag column is accepted only when its heading specifies a time unit.
        # Bare lag_frames must not be mistaken for seconds.
        has_time_lag = "lag" in name and any(
            unit in name for unit in ("seconds", "second", "_sec", "_s", "millisecond", "_ms")
        )
        if "offset" not in name and not has_time_lag:
            continue
        if any(word in name for word in ("ground_truth", "expected", "error", "difference")):
            continue
        score = 0
        if "estimated" in name:
            score += 100
        if "offset" in name:
            score += 50
        if "seconds" in name or name.endswith("_sec") or name.endswith("_s"):
            score += 20
        if "lag" in name:
            score -= 10
        candidates.append((score, col))
    return sorted(candidates, reverse=True, key=lambda item: item[0])[0][1] if candidates else None


def extract_case_number(value):
    # Numeric case ID
    try:
        number = float(value)
        if number.is_integer() and 1 <= int(number) <= 22:
            return int(number)
    except (TypeError, ValueError):
        pass

    text = str(value)
    patterns = [
        r"^\s*0*(\d{1,2})(?:[\s_.-]|$)",
        r"case[\s_-]*0*(\d{1,2})",
        r"(?:^|[/\\])0*(\d{1,2})[_\s.-]",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            number = int(match.group(1))
            if 1 <= number <= 22:
                return number

    # Fallback: first standalone 1- or 2-digit number in the label
    for match in re.finditer(r"(?<!\d)(\d{1,2})(?!\d)", text):
        number = int(match.group(1))
        if 1 <= number <= 22:
            return number
    return None


def to_seconds(value, column_name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    name = norm_name(column_name)
    if "millisecond" in name or name.endswith("_ms") or "_ms_" in name:
        return number / 1000.0
    # The generated scripts are expected to report offsets in seconds
    # unless the column heading explicitly says milliseconds.
    return number


def load_results(algorithm, csv_path):
    if not csv_path.exists():
        print(f"[MISSING FILE] {algorithm}: {csv_path}")
        return {}

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        print(f"[READ ERROR] {algorithm}: {exc}")
        return {}

    if df.empty:
        print(f"[EMPTY CSV] {algorithm}")
        return {}

    case_col = find_case_column(df)
    offset_col = find_offset_column(df)

    if case_col is None or offset_col is None:
        print(f"\n[COULD NOT DETECT COLUMNS] {algorithm}")
        print(f"CSV: {csv_path}")
        print(f"Columns found: {list(df.columns)}")
        print("Please share these column names so the script can be adjusted.")
        return {}

    print(f"[LOADED] {algorithm}: case='{case_col}', offset='{offset_col}'")

    results = {}
    for _, row in df.iterrows():
        case_no = extract_case_number(row[case_col])
        if case_no is None:
            continue
        estimate = to_seconds(row[offset_col], offset_col)
        if case_no not in results or (
            not np.isfinite(results[case_no]) and np.isfinite(estimate)
        ):
            results[case_no] = estimate
    return results


# Read each algorithm CSV and calculate errors for all 22 cases.
rows = []
for algorithm, csv_path in ALGORITHMS.items():
    estimates = load_results(algorithm, csv_path)

    for case_no in range(1, 23):
        gt = GROUND_TRUTH[case_no]
        estimated = estimates.get(case_no, np.nan)

        if np.isfinite(estimated):
            error_seconds = abs(estimated - gt)
            error_ms = error_seconds * 1000.0
            status = "OK"
        else:
            error_seconds = np.nan
            error_ms = np.nan
            status = "MISSING_ESTIMATE"

        rows.append({
            "algorithm": algorithm,
            "case_number": case_no,
            "test_case": f"{case_no:02d}",
            "estimated_offset_seconds": estimated,
            "ground_truth_offset_seconds": gt,
            "absolute_error_seconds": error_seconds,
            "absolute_error_ms": error_ms,
            "within_50ms": bool(error_ms <= SUCCESS_TOLERANCE_MS) if np.isfinite(error_ms) else False,
            "status": status,
        })

per_case = pd.DataFrame(rows)
per_case_file = OUTPUT_DIR / "per_case_offset_errors.csv"
per_case.to_csv(per_case_file, index=False)

# Calculate MAE, RMSE and success rate for each algorithm.
summary_rows = []
for algorithm in ALGORITHMS:
    subset = per_case[
        (per_case["algorithm"] == algorithm)
        & per_case["absolute_error_ms"].notna()
    ]
    errors_s = subset["absolute_error_seconds"].to_numpy(dtype=float)
    errors_ms = subset["absolute_error_ms"].to_numpy(dtype=float)

    if len(errors_ms):
        mae_s = float(np.mean(np.abs(errors_s)))
        rmse_s = float(np.sqrt(np.mean(errors_s ** 2)))
        mae_ms = mae_s * 1000
        rmse_ms = rmse_s * 1000
        success = float(np.mean(errors_ms <= SUCCESS_TOLERANCE_MS) * 100)
    else:
        mae_s = rmse_s = mae_ms = rmse_ms = success = np.nan

    summary_rows.append({
        "algorithm": algorithm,
        "cases_with_estimates": len(subset),
        "total_cases": 22,
        "missing_cases": 22 - len(subset),
        "MAE_seconds": mae_s,
        "MAE_ms": mae_ms,
        "RMSE_seconds": rmse_s,
        "RMSE_ms": rmse_ms,
        "success_rate_within_50ms_percent": success,
    })

summary = pd.DataFrame(summary_rows).sort_values("MAE_ms", na_position="last")
summary_file = OUTPUT_DIR / "algorithm_summary.csv"
summary.to_csv(summary_file, index=False)

# Print the detailed errors and summary.
pd.set_option("display.max_rows", 100)
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 20)

print("\n" + "=" * 100)
print("PER-CASE ABSOLUTE OFFSET ERRORS (milliseconds)")
print("=" * 100)
for algorithm in ALGORITHMS:
    subset = per_case[per_case["algorithm"] == algorithm]
    print(f"\n--- {algorithm} ---")
    columns = [
        "test_case", "estimated_offset_seconds",
        "ground_truth_offset_seconds", "absolute_error_ms", "status"
    ]
    print(subset[columns].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

print("\n" + "=" * 100)
print("ALGORITHM SUMMARY (lower MAE/RMSE is better)")
print("=" * 100)
print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\nSaved reports:")
print(f"  Per-case errors: {per_case_file}")
print(f"  Algorithm summary: {summary_file}")

if not any(path.exists() for path in ALGORITHMS.values()):
    print("\nWARNING: None of the expected CSV files were found.")
    print("Check that this script is in the Synchronisation root folder.")
    sys.exit(1)

print(f"\nSuccess rate tolerance: {SUCCESS_TOLERANCE_MS:.0f} ms")
print("Reminder: these metrics assess global start-offset accuracy, not internal drift/local alignment.")
