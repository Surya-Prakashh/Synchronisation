"""
Compare six visual synchronization algorithms against frame-level ground truth.

The metrics score source-frame pairing for every Camera A frame, not only a
global start offset. Ground-truth source mappings are reconstructed from
edge_case_videos/ground_truth.json and the same deterministic transformations
used to generate the edge-case videos.

Outputs:
    results/ground_truth_comparison/per_case_offset_errors.csv
    results/ground_truth_comparison/per_case_frame_pair_scores.csv
    results/ground_truth_comparison/algorithm_summary.csv
"""

from pathlib import Path
import json
import re
import sys

import cv2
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

SUCCESS_TOLERANCE_MS = 50.0
MANIFEST_PATH = ROOT_DIR / "edge_case_videos" / "ground_truth.json"
SOURCE_VIDEO_PATH = ROOT_DIR / "flipped_video.mp4"
DYNAMIC_SEGMENTS_PATH = RESULTS_DIR / "orb_dynamic" / "orb_dynamic_segment_details.csv"


def norm_name(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def find_case_column(df):
    preferred = ["case", "case_name", "case_id", "test_case",
                 "video", "video_name", "filename", "file_name", "name"]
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
    return number


def load_results(algorithm, csv_path):
    if not csv_path.exists():
        print(f"[MISSING FILE] {algorithm}: {csv_path}")
        return {}, None
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        print(f"[READ ERROR] {algorithm}: {exc}")
        return {}, None
    if df.empty:
        print(f"[EMPTY CSV] {algorithm}")
        return {}, df

    case_col = find_case_column(df)
    offset_col = find_offset_column(df)
    if case_col is None or offset_col is None:
        print(f"\n[COULD NOT DETECT COLUMNS] {algorithm}")
        print(f"CSV: {csv_path}")
        print(f"Columns found: {list(df.columns)}")
        return {}, df

    print(f"[LOADED] {algorithm}: case='{case_col}', offset='{offset_col}'")
    results = {}
    status_col = next(
        (col for col in df.columns if norm_name(col) == "status"),
        None,
    )
    for _, row in df.iterrows():
        case_no = extract_case_number(row[case_col])
        if case_no is None:
            continue
        if status_col is not None:
            status = str(row[status_col]).strip().upper()
            if status == "LOW_CONFIDENCE":
                estimate = np.nan
            else:
                estimate = to_seconds(row[offset_col], offset_col)
        else:
            estimate = to_seconds(row[offset_col], offset_col)
        if case_no not in results or (
            not np.isfinite(results[case_no]) and np.isfinite(estimate)
        ):
            results[case_no] = estimate
    return results, df


def video_frame_count(path):
    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if capture.isOpened() else 0
    capture.release()
    return count


def reconstruct_b_source_sequence(case_no, parameters, source_count):
    if case_no == 1:
        k = int(parameters["removed_initial_frames"])
        return list(range(k, source_count))
    if case_no == 2:
        k = int(parameters["removed_initial_frames"])
        return list(range(k, source_count))
    if case_no == 3:
        rate = float(parameters["clock_rate_factor"])
        return [min(int(i * rate), source_count - 1)
                for i in range(source_count)]
    if case_no == 4:
        skipped = set(parameters["skipped_source_indices"])
        repeated = set(parameters["repeated_source_indices"])
        sequence = []
        for i in range(source_count):
            if i in skipped:
                continue
            sequence.append(i)
            if i in repeated:
                sequence.append(i)
        return sequence
    if case_no == 5:
        dropped = set(parameters["dropped_source_frame_indices"])
        return [i for i in range(source_count) if i not in dropped]
    if case_no == 6:
        duplicated = set(parameters["duplicated_after_source_indices"])
        sequence = []
        for i in range(source_count):
            sequence.append(i)
            if i in duplicated:
                sequence.append(i)
        return sequence
    if case_no == 7:
        sequence = list(range(source_count))
        for i, j in parameters["swapped_frame_pairs"]:
            sequence[i], sequence[j] = sequence[j], sequence[i]
        return sequence
    if case_no == 8:
        missing = int(parameters["missing_source_frame_index"])
        return [i for i in range(source_count) if i != missing]
    if case_no == 10:
        sequence = list(range(source_count))
        anomalies = {event["source_index"]: event["event"]
                     for event in parameters["timestamp_anomaly_events"]}
        output = []
        for i in sequence:
            output.append(i)
            if anomalies.get(i) == "duplicate":
                output.append(i)
        return output
    if case_no == 11:
        start = int(parameters["start_trim_frames"])
        end = int(parameters["end_trim_frames"])
        return list(range(start, source_count - end))
    if case_no == 12:
        start = int(parameters["source_start_frame"])
        end = int(parameters["source_end_frame_exclusive"])
        return list(range(start, end))
    if case_no == 13:
        return list(range(source_count))
    if case_no == 14:
        lo, hi = parameters["missing_source_interval"]
        return list(range(source_count))[:lo] + list(range(source_count))[hi:]
    if case_no == 15:
        lo, hi = parameters["repeated_source_interval"]
        source = list(range(source_count))
        return source[:hi] + source[lo:hi] + source[hi:]
    if case_no == 16:
        lo, hi = parameters["interruption_source_interval"]
        source = list(range(source_count))
        return source[:lo] + source[hi:]
    if case_no == 17:
        end = int(parameters["camera_b_frame_count"])
        return list(range(end))
    if case_no == 21:
        retained = int(source_count * float(parameters["retained_source_fraction"]))
        return list(range(retained))
    if case_no == 22:
        target_frames = int(parameters["target_duration_seconds"] * 30.322)
        repeat_count = int(parameters["repeat_count"])
        long_source = (list(range(source_count)) * repeat_count)[:target_frames]
        rate = 1.0 + float(parameters["drift_ppm"]) / 1_000_000.0
        indices = np.minimum(
            (np.arange(target_frames) * rate).astype(int),
            target_frames - 1,
        )
        return [long_source[int(i)] for i in indices]
    return list(range(source_count))


def interval_ranges(indices):
    indices = sorted(set(int(i) for i in indices))
    if not indices:
        return ""
    ranges = []
    start = previous = indices[0]
    for value in indices[1:]:
        if value == previous + 1:
            previous = value
        else:
            ranges.append(str(start) if start == previous else f"{start}-{previous}")
            start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(ranges)


def dynamic_pair_for_frame(case_no, a_index, a_fps, segments_df):
    if segments_df is None:
        return None
    a_time = a_index / a_fps
    rows = segments_df[
        segments_df["case"].astype(str).map(extract_case_number) == case_no
    ]
    for _, row in rows.iterrows():
        start_a = float(row["start_a_s"])
        end_a = float(row["end_a_s"])
        if start_a - 1.0e-9 <= a_time <= end_a + 1.0e-9:
            start_b = float(row["start_b_s"])
            end_b = float(row["end_b_s"])
            span = end_a - start_a
            if span <= 0:
                return None
            b_time = start_b + (a_time - start_a) / span * (end_b - start_b)
            b_fps_row = row.get("b_fps", None)
            if b_fps_row is None:
                return int(round(b_time * 30.322))
            return int(round(b_time * float(b_fps_row)))
    return None


def constant_pair_for_frame(a_index, a_fps, b_fps, offset):
    if not np.isfinite(offset):
        return None
    a_time = a_index / a_fps
    b_index = int(round((a_time - offset) * b_fps))
    return b_index


def score_frame_pairs(algorithm, case_no, estimate, df, segments_df,
                      a_frames, b_sequence, a_fps, b_fps):
    if algorithm == "Dynamic ORB" and df is not None:
        status_col = next(
            (col for col in df.columns if norm_name(col) == "status"),
            None,
        )
        case_col = find_case_column(df)
        if status_col is not None and case_col is not None:
            for _, row in df.iterrows():
                if extract_case_number(row[case_col]) == case_no:
                    if str(row[status_col]).strip().upper() == "LOW_CONFIDENCE":
                        true_gap_indices = set(
                            i for i in range(a_frames) if i not in set(b_sequence)
                        )
                        return {
                            "exact_pair_percent": 0.0,
                            "within_one_frame_percent": 0.0,
                            "a_frames_evaluated": a_frames,
                            "true_gap_count": len(true_gap_indices),
                            "true_gaps": interval_ranges(true_gap_indices),
                            "detected_gap_count": a_frames,
                            "detected_gaps": interval_ranges(range(a_frames)),
                            "gap_match_count": len(true_gap_indices),
                            "gap_recall_percent": 100.0 * len(true_gap_indices) / max(1, len(true_gap_indices)),
                            "gap_precision_percent": 100.0 * len(true_gap_indices) / max(1, a_frames),
                        }
                    break

    true_positions = {}
    for b_index, source_index in enumerate(b_sequence):
        true_positions.setdefault(source_index, []).append(b_index)

    exact = 0
    within_one = 0
    paired_a = set()
    missing_pair_for_a = []

    for a_index in range(a_frames):
        if algorithm == "Dynamic ORB":
            paired_b = dynamic_pair_for_frame(case_no, a_index, a_fps, segments_df)
        else:
            paired_b = constant_pair_for_frame(a_index, a_fps, b_fps, estimate)

        if paired_b is None or paired_b < 0 or paired_b >= len(b_sequence):
            missing_pair_for_a.append(a_index)
            continue

        paired_a.add(a_index)
        true_positions_for_a = true_positions.get(a_index, [])
        if paired_b in true_positions_for_a:
            exact += 1
        if true_positions_for_a:
            distance = min(abs(paired_b - position) for position in true_positions_for_a)
            if distance <= 1:
                within_one += 1

    true_gap_indices = {
        i for i in range(a_frames)
        if i not in set(b_sequence)
    }
    detected_gap_indices = set(missing_pair_for_a)
    overlap = true_gap_indices & detected_gap_indices

    denominator = max(1, a_frames)
    exact_percent = 100.0 * exact / denominator
    within_one_percent = 100.0 * within_one / denominator
    gap_recall = 100.0 * len(overlap) / max(1, len(true_gap_indices))
    gap_precision = 100.0 * len(overlap) / max(1, len(detected_gap_indices))

    return {
        "exact_pair_percent": exact_percent,
        "within_one_frame_percent": within_one_percent,
        "a_frames_evaluated": a_frames,
        "true_gap_count": len(true_gap_indices),
        "true_gaps": interval_ranges(true_gap_indices),
        "detected_gap_count": len(detected_gap_indices),
        "detected_gaps": interval_ranges(detected_gap_indices),
        "gap_match_count": len(overlap),
        "gap_recall_percent": gap_recall,
        "gap_precision_percent": gap_precision,
    }


manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
cases = {int(case["case"]): case for case in manifest["cases"]}

source_count = video_frame_count(SOURCE_VIDEO_PATH)
camera_a = ROOT_DIR / "dataset.mp4"
capture_a = cv2.VideoCapture(str(camera_a))
a_fps = float(capture_a.get(cv2.CAP_PROP_FPS))
a_frames = int(capture_a.get(cv2.CAP_PROP_FRAME_COUNT))
capture_a.release()

if source_count <= 0:
    source_count = a_frames
if a_frames <= 0:
    raise RuntimeError(f"Could not read Camera A frame count: {camera_a}")
if a_fps <= 0:
    raise RuntimeError(f"Could not read Camera A FPS: {camera_a}")

segments_df = None
if DYNAMIC_SEGMENTS_PATH.exists():
    segments_df = pd.read_csv(DYNAMIC_SEGMENTS_PATH)

offset_rows = []
pair_rows = []

for algorithm, csv_path in ALGORITHMS.items():
    estimates, df = load_results(algorithm, csv_path)

    for case_no in range(1, 23):
        gt_entry = cases[case_no]
        b_fps = float(gt_entry["fps_written"])
        b_sequence = reconstruct_b_source_sequence(
            case_no,
            gt_entry["parameters"],
            source_count,
        )
        parameters = gt_entry["parameters"]
        if "nominal_offset_seconds" in parameters:
            gt = float(parameters["nominal_offset_seconds"])
        elif case_no == 11:
            gt = int(parameters["start_trim_frames"]) / b_fps
        elif case_no == 12:
            gt = int(parameters["source_start_frame"]) / b_fps
        else:
            gt = 0.0
        estimated = estimates.get(case_no, np.nan)

        if np.isfinite(estimated):
            error_seconds = abs(estimated - gt)
            error_ms = error_seconds * 1000.0
            status = "OK"
        else:
            error_seconds = np.nan
            error_ms = np.nan
            status = "MISSING_ESTIMATE"

        offset_rows.append({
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

        frame_scores = score_frame_pairs(
            algorithm,
            case_no,
            estimated,
            df,
            segments_df,
            a_frames,
            b_sequence,
            a_fps,
            b_fps,
        )
        pair_rows.append({
            "algorithm": algorithm,
            "case_number": case_no,
            "test_case": f"{case_no:02d}",
            **frame_scores,
        })


per_case = pd.DataFrame(offset_rows)
per_case_file = OUTPUT_DIR / "per_case_offset_errors.csv"
per_case.to_csv(per_case_file, index=False)

pair_scores = pd.DataFrame(pair_rows)
pair_scores_file = OUTPUT_DIR / "per_case_frame_pair_scores.csv"
pair_scores.to_csv(pair_scores_file, index=False)

summary_rows = []
for algorithm in ALGORITHMS:
    subset_offsets = per_case[
        (per_case["algorithm"] == algorithm)
        & per_case["absolute_error_ms"].notna()
    ]
    errors_s = subset_offsets["absolute_error_seconds"].to_numpy(dtype=float)
    errors_ms = subset_offsets["absolute_error_ms"].to_numpy(dtype=float)

    if len(errors_ms):
        mae_s = float(np.mean(errors_s))
        rmse_s = float(np.sqrt(np.mean(errors_s ** 2)))
        mae_ms = mae_s * 1000
        rmse_ms = rmse_s * 1000
        success = float(np.mean(errors_ms <= SUCCESS_TOLERANCE_MS) * 100)
    else:
        mae_s = rmse_s = mae_ms = rmse_ms = success = np.nan

    subset_pairs = pair_scores[pair_scores["algorithm"] == algorithm]
    summary_rows.append({
        "algorithm": algorithm,
        "cases_with_estimates": len(subset_offsets),
        "total_cases": 22,
        "missing_cases": 22 - len(subset_offsets),
        "MAE_seconds": mae_s,
        "MAE_ms": mae_ms,
        "RMSE_seconds": rmse_s,
        "RMSE_ms": rmse_ms,
        "success_rate_within_50ms_percent": success,
        "mean_exact_pair_percent": float(subset_pairs["exact_pair_percent"].mean()),
        "mean_within_one_frame_percent": float(subset_pairs["within_one_frame_percent"].mean()),
        "mean_gap_recall_percent": float(subset_pairs["gap_recall_percent"].mean()),
        "mean_gap_precision_percent": float(subset_pairs["gap_precision_percent"].mean()),
    })

summary = pd.DataFrame(summary_rows).sort_values(
    ["mean_exact_pair_percent", "MAE_ms"],
    ascending=[False, True],
    na_position="last",
)
summary_file = OUTPUT_DIR / "algorithm_summary.csv"
summary.to_csv(summary_file, index=False)

pd.set_option("display.max_rows", 100)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

print("\n" + "=" * 100)
print("FRAME-PAIR ACCURACY AND GAPS")
print("=" * 100)
print(pair_scores.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\n" + "=" * 100)
print("ALGORITHM SUMMARY")
print("=" * 100)
print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\nSaved reports:")
print(f"  Per-case offset errors: {per_case_file}")
print(f"  Per-case frame-pair scores: {pair_scores_file}")
print(f"  Algorithm summary: {summary_file}")

if not any(path.exists() for path in ALGORITHMS.values()):
    print("\nWARNING: None of the expected CSV files were found.")
    sys.exit(1)
