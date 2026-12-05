"""
VISUAL TEMPORAL CROSS-CORRELATION SYNCHRONIZATION
================================================

Purpose
-------
Estimate the temporal offset between:
    Camera A: dataset.mp4
    Camera B: every MP4 inside edge_case_videos/

This version focuses on temporal cross-correlation of visual-change signals.
It does NOT read MP4 PTS or camera capture timestamps to estimate the offset.

How the visual signal is built
------------------------------
For each sampled frame, calculate three image-derived measurements:
  1. Grayscale frame-change energy (mean absolute difference).
  2. Edge-change energy (change in Canny edge maps).
  3. HSV histogram-change energy (change in colour distribution).

The three channels are normalized and combined into a single visual activity
signal for each camera. Normalized cross-correlation is then evaluated at
different temporal lags.

Positive offset means Camera B started later than Camera A.

Install:
    pip install opencv-python numpy

Run:
    python cross_correlation_sync.py

Expected structure:
    Synchronisation/
        dataset.mp4
        edge_case_videos/
            01_....mp4
            ...
        cross_correlation_sync.py

Outputs:
    results/cross_correlation/
        <case>_cross_correlation_split.mp4
        cross_correlation_results.csv

Important:
- This is a visual signal cross-correlation baseline.
- It estimates one global constant offset per video.
- It does not correct clock drift or internal discontinuities.
- Sampling at 10 Hz gives a nominal 100 ms lag step.
- FPS is used only to map decoded frame indices to local elapsed seconds.
  Camera capture timestamps and MP4 PTS are not used for offset estimation.
"""

# SHARED OFFSET CONVENTION:
# offset_seconds = Camera B start time - Camera A start time.
# Positive => Camera B started later; align with time_B = time_A - offset.


import csv
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

CAMERA_A_PATH = Path("dataset.mp4")
CAMERA_B_DIR = Path("edge_case_videos")
OUTPUT_DIR = Path("results") / "cross_correlation"

SAMPLE_FPS = 10.0
ANALYSIS_WIDTH = 320
ANALYSIS_HEIGHT = 180
CROP_TOP_FRACTION = 0.12

MAX_OFFSET_SECONDS = 120.0
MIN_OVERLAP_SECONDS = 2.0

# Minimum correlation for a result to be labelled ESTIMATED.
# This is an initial heuristic threshold and should be calibrated on
# the 22 labelled test cases.
MIN_CORRELATION = 0.20

# Visual signal weights. The weights are normalized during combination.
WEIGHT_FRAME_CHANGE = 0.50
WEIGHT_EDGE_CHANGE = 0.30
WEIGHT_HISTOGRAM_CHANGE = 0.20

# Histogram configuration.
HIST_BINS = (16, 8, 8)  # H, S, V bins

OUTPUT_FOURCC = "mp4v"


# ============================================================
# 2. VIDEO METADATA AND FRAME SAMPLING
# ============================================================

def get_video_info(path):
    """Read nominal FPS and frame count using OpenCV."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if fps <= 0:
        raise RuntimeError(f"Invalid FPS for {path}")

    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration": frame_count / fps if frame_count else 0.0,
    }


def prepare_frame(frame):
    """Remove title strip and resize frame for consistent analysis."""
    crop_y = int(frame.shape[0] * CROP_TOP_FRACTION)
    if crop_y < frame.shape[0] - 10:
        frame = frame[crop_y:, :]

    return cv2.resize(
        frame,
        (ANALYSIS_WIDTH, ANALYSIS_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )


def sample_video(path, fps):
    """
    Decode and sample video frames at SAMPLE_FPS.

    The local sample time is frame_index / nominal FPS. No PTS is read.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    frames = []
    times = []
    interval = 1.0 / SAMPLE_FPS
    next_sample_time = 0.0
    frame_index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        local_time = frame_index / fps
        if local_time + 1e-9 >= next_sample_time:
            frames.append(prepare_frame(frame))
            times.append(local_time)
            next_sample_time += interval

        frame_index += 1

    cap.release()
    return frames, np.asarray(times, dtype=np.float64)


# ============================================================
# 3. BUILD VISUAL CHANGE SIGNALS
# ============================================================

def hsv_histogram(frame):
    """Calculate a normalized HSV histogram for one frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        list(HIST_BINS),
        [0, 180, 0, 256, 0, 256],
    )
    cv2.normalize(histogram, histogram, alpha=1.0, norm_type=cv2.NORM_L1)
    return histogram


def extract_visual_change_channels(frames):
    """
    Create three temporal visual-change channels.

    Each channel has one value per transition between consecutive frames.

    A. Frame-change energy:
       Mean absolute grayscale pixel difference.

    B. Edge-change energy:
       Fractional change in Canny edge pixels.

    C. Histogram-change energy:
       Bhattacharyya distance between consecutive HSV histograms.

    These signals are image-derived. No camera timestamps are involved.
    """
    if len(frames) < 2:
        return {
            "frame_change": np.empty(0, dtype=np.float64),
            "edge_change": np.empty(0, dtype=np.float64),
            "histogram_change": np.empty(0, dtype=np.float64),
        }

    frame_change = []
    edge_change = []
    histogram_change = []

    previous_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    previous_edges = cv2.Canny(previous_gray, 60, 150)
    previous_hist = hsv_histogram(frames[0])

    for frame in frames[1:]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 150)
        current_hist = hsv_histogram(frame)

        # A: mean absolute grayscale pixel difference, normalized to 0..1.
        difference = cv2.absdiff(previous_gray, gray)
        frame_energy = float(np.mean(difference) / 255.0)

        # B: how much the edge map changed between the two frames.
        edge_difference = cv2.absdiff(previous_edges, edges)
        edge_energy = float(np.mean(edge_difference) / 255.0)

        # C: histogram distance measures changes in the frame's colour
        # distribution. It can complement pixel changes when the camera
        # view or lighting differs.
        hist_distance = float(
            cv2.compareHist(
                previous_hist,
                current_hist,
                cv2.HISTCMP_BHATTACHARYYA,
            )
        )

        frame_change.append(frame_energy)
        edge_change.append(edge_energy)
        histogram_change.append(hist_distance)

        previous_gray = gray
        previous_edges = edges
        previous_hist = current_hist

    return {
        "frame_change": np.asarray(frame_change, dtype=np.float64),
        "edge_change": np.asarray(edge_change, dtype=np.float64),
        "histogram_change": np.asarray(histogram_change, dtype=np.float64),
    }


# ============================================================
# 4. NORMALIZE AND COMBINE THE VISUAL CHANNELS
# ============================================================

def robust_standardize(values):
    """Robust z-score using median and median absolute deviation."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return values

    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))

    if mad > 1e-9:
        return (values - median) / (1.4826 * mad)

    std = float(np.std(values))
    if std > 1e-9:
        return (values - np.mean(values)) / std

    return np.zeros_like(values)


def combine_visual_channels(channels):
    """
    Standardize each channel and combine using configured weights.

    Each channel is normalized independently because its raw numeric range
    differs from the others.
    """
    frame_signal = robust_standardize(channels["frame_change"])
    edge_signal = robust_standardize(channels["edge_change"])
    hist_signal = robust_standardize(channels["histogram_change"])

    if not (
        len(frame_signal) == len(edge_signal) == len(hist_signal)
    ):
        raise ValueError("Visual signal channels have inconsistent lengths.")

    total_weight = (
        WEIGHT_FRAME_CHANGE
        + WEIGHT_EDGE_CHANGE
        + WEIGHT_HISTOGRAM_CHANGE
    )

    if total_weight <= 0:
        raise ValueError("Visual channel weights must sum to a positive value.")

    combined = (
        WEIGHT_FRAME_CHANGE * frame_signal
        + WEIGHT_EDGE_CHANGE * edge_signal
        + WEIGHT_HISTOGRAM_CHANGE * hist_signal
    ) / total_weight

    return robust_standardize(combined)


# ============================================================
# 5. NORMALIZED CROSS-CORRELATION
# ============================================================

def correlation_at_lag(signal_a, signal_b, lag):
    """
    Pearson normalized cross-correlation for one integer lag.

    Positive offset:
        compare A[offset:] with B[0:]
        Camera B started later than Camera A.

    Negative offset:
        compare A[0:] with B[-offset:]
        Camera B started earlier than Camera A.
    """
    if lag >= 0:
        start_a = lag
        overlap = min(len(signal_a) - start_a, len(signal_b))
        if overlap < 3:
            return None, 0
        a = signal_a[start_a:start_a + overlap]
        b = signal_b[:overlap]
    else:
        start_b = -lag
        overlap = min(len(signal_a), len(signal_b) - start_b)
        if overlap < 3:
            return None, 0
        a = signal_a[:overlap]
        b = signal_b[start_b:start_b + overlap]

    a = a - np.mean(a)
    b = b - np.mean(b)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator < 1e-10:
        return None, overlap

    return float(np.dot(a, b) / denominator), overlap


def estimate_offset(signal_a, signal_b):
    """Search candidate lags and return the strongest correlation peak."""
    if len(signal_a) < 3 or len(signal_b) < 3:
        return None

    max_lag_samples = int(round(MAX_OFFSET_SECONDS * SAMPLE_FPS))
    min_overlap_samples = max(
        3,
        int(round(MIN_OVERLAP_SECONDS * SAMPLE_FPS)),
    )

    candidates = []

    for lag in range(-max_lag_samples, max_lag_samples + 1):
        correlation, overlap = correlation_at_lag(
            signal_a, signal_b, lag
        )

        if correlation is None or overlap < min_overlap_samples:
            continue

        candidates.append({
            "lag_samples": lag,
            "offset_seconds": lag / SAMPLE_FPS,
            "correlation": correlation,
            "overlap_samples": overlap,
        })

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item["correlation"],
        reverse=True,
    )
    best = candidates[0]

    # Ignore neighbouring lag positions when finding a competing peak.
    # This avoids treating the shoulders of the same broad peak as a
    # separate match.
    alternatives = [
        item["correlation"]
        for item in candidates[1:]
        if abs(item["offset_seconds"] - best["offset_seconds"]) >= 0.5
    ]
    second_peak = max(alternatives) if alternatives else 0.0

    # A heuristic diagnostic, not a calibrated probability.
    peak_margin = max(0.0, best["correlation"] - second_peak)
    confidence = max(0.0, best["correlation"]) * (1.0 + peak_margin)

    status = (
        "ESTIMATED"
        if best["correlation"] >= MIN_CORRELATION
        else "LOW_CONFIDENCE"
    )

    return {
        "offset_seconds": best["offset_seconds"],
        "best_correlation": best["correlation"],
        "second_peak_correlation": second_peak,
        "confidence_heuristic": confidence,
        "overlap_samples": best["overlap_samples"],
        "status": status,
    }


# ============================================================
# 6. GENERATE SYNCHRONIZED SIDE-BY-SIDE VIDEO
# ============================================================

def render_split_video(
    path_a,
    path_b,
    info_a,
    info_b,
    offset_seconds,
    output_path,
):
    """
    Render corresponding video frames side by side.

    offset = Camera B start time - Camera A start time
    B local time = A local time - offset
    """
    cap_a = cv2.VideoCapture(str(path_a))
    cap_b = cv2.VideoCapture(str(path_b))

    if not cap_a.isOpened() or not cap_b.isOpened():
        cap_a.release()
        cap_b.release()
        raise RuntimeError("Could not reopen videos for rendering.")

    start_a = max(0.0, offset_seconds)
    end_a = min(
        info_a["duration"],
        offset_seconds + info_b["duration"],
    )

    if end_a <= start_a:
        cap_a.release()
        cap_b.release()
        raise RuntimeError("No overlap for this estimated offset.")

    output_fps = info_a["fps"]
    total_frames = int((end_a - start_a) * output_fps)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (ANALYSIS_WIDTH * 2, ANALYSIS_HEIGHT),
    )

    if not writer.isOpened():
        cap_a.release()
        cap_b.release()
        raise RuntimeError(f"Could not create output: {output_path}")

    written = 0

    for index in range(total_frames):
        time_a = start_a + index / output_fps
        time_b = time_a - offset_seconds

        frame_index_a = int(round(time_a * info_a["fps"]))
        frame_index_b = int(round(time_b * info_b["fps"]))

        cap_a.set(cv2.CAP_PROP_POS_FRAMES, frame_index_a)
        cap_b.set(cv2.CAP_PROP_POS_FRAMES, frame_index_b)

        ok_a, frame_a = cap_a.read()
        ok_b, frame_b = cap_b.read()

        if not ok_a or not ok_b:
            break

        frame_a = cv2.resize(
            frame_a, (ANALYSIS_WIDTH, ANALYSIS_HEIGHT)
        )
        frame_b = cv2.resize(
            frame_b, (ANALYSIS_WIDTH, ANALYSIS_HEIGHT)
        )

        cv2.putText(
            frame_a, "CAMERA A", (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
        )
        cv2.putText(
            frame_b, "CAMERA B", (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2
        )

        writer.write(np.hstack((frame_a, frame_b)))
        written += 1

    writer.release()
    cap_a.release()
    cap_b.release()
    return written


# ============================================================
# 7. PROCESS ONE EDGE-CASE VIDEO
# ============================================================

def process_case(path_a, path_b, info_a, case_number):
    print("\n" + "=" * 72)
    print(f"[{case_number}] Processing {path_b.name}")
    print("=" * 72)

    info_b = get_video_info(path_b)

    print("Sampling Camera A...")
    frames_a, _ = sample_video(path_a, info_a["fps"])

    print("Sampling Camera B...")
    frames_b, _ = sample_video(path_b, info_b["fps"])

    print(f"Sampled frames: A={len(frames_a)}, B={len(frames_b)}")

    print("Extracting visual-change signals for Camera A...")
    channels_a = extract_visual_change_channels(frames_a)

    print("Extracting visual-change signals for Camera B...")
    channels_b = extract_visual_change_channels(frames_b)

    signal_a = combine_visual_channels(channels_a)
    signal_b = combine_visual_channels(channels_b)

    print("Searching temporal lag using normalized cross-correlation...")
    estimate = estimate_offset(signal_a, signal_b)

    if estimate is None:
        estimate = {
            "offset_seconds": 0.0,
            "best_correlation": 0.0,
            "second_peak_correlation": 0.0,
            "confidence_heuristic": 0.0,
            "overlap_samples": 0,
            "status": "FAILED",
        }

    output_path = OUTPUT_DIR / (
        f"{path_b.stem}_cross_correlation_split.mp4"
    )

    try:
        written = render_split_video(
            path_a,
            path_b,
            info_a,
            info_b,
            estimate["offset_seconds"],
            output_path,
        )
    except Exception as error:
        print(f"Estimated-offset rendering failed: {error}")
        print("Rendering a zero-offset diagnostic video instead.")
        written = render_split_video(
            path_a,
            path_b,
            info_a,
            info_b,
            0.0,
            output_path,
        )

    print(
        "Estimated offset (B relative to A): "
        f"{estimate['offset_seconds']:+.3f} seconds"
    )
    print(f"Best correlation: {estimate['best_correlation']:.5f}")
    print(
        "Second peak correlation: "
        f"{estimate['second_peak_correlation']:.5f}"
    )
    print(
        "Confidence heuristic: "
        f"{estimate['confidence_heuristic']:.5f}"
    )
    print(f"Status: {estimate['status']}")
    print(f"Saved: {output_path}")

    return {
        "case": path_b.name,
        "camera_a_fps": info_a["fps"],
        "camera_b_fps": info_b["fps"],
        "camera_a_frames": info_a["frame_count"],
        "camera_b_frames": info_b["frame_count"],
        "camera_a_duration_seconds": info_a["duration"],
        "camera_b_duration_seconds": info_b["duration"],
        "sample_fps": SAMPLE_FPS,
        "sampled_frames_a": len(frames_a),
        "sampled_frames_b": len(frames_b),
        "estimated_offset_seconds": estimate["offset_seconds"],
        "best_correlation": estimate["best_correlation"],
        "second_peak_correlation": estimate["second_peak_correlation"],
        "confidence_heuristic": estimate["confidence_heuristic"],
        "overlap_samples": estimate["overlap_samples"],
        "status": estimate["status"],
        "output_video": str(output_path),
        "output_frames": written,
    }


# ============================================================
# 8. MAIN: PROCESS ALL CAMERA B EDGE CASES
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CAMERA_A_PATH.exists():
        raise FileNotFoundError(
            f"Camera A video not found: {CAMERA_A_PATH.resolve()}"
        )

    if not CAMERA_B_DIR.exists():
        raise FileNotFoundError(
            f"Camera B directory not found: {CAMERA_B_DIR.resolve()}"
        )

    camera_b_videos = sorted(CAMERA_B_DIR.glob("*.mp4"))
    if not camera_b_videos:
        raise FileNotFoundError(
            f"No MP4 videos found in {CAMERA_B_DIR.resolve()}"
        )

    info_a = get_video_info(CAMERA_A_PATH)

    print("=" * 72)
    print("VISUAL TEMPORAL CROSS-CORRELATION SYNCHRONIZATION")
    print("=" * 72)
    print(f"Camera A: {CAMERA_A_PATH}")
    print(f"Camera B cases: {len(camera_b_videos)}")
    print(f"Camera A FPS: {info_a['fps']:.3f}")
    print(f"Sampling rate: {SAMPLE_FPS} Hz")
    print(f"Offset search: +/- {MAX_OFFSET_SECONDS} seconds")
    print("Offset source: visual change signals; MP4 PTS is not used.")

    results = []

    for number, path_b in enumerate(camera_b_videos, start=1):
        try:
            result = process_case(
                CAMERA_A_PATH,
                path_b,
                info_a,
                number,
            )
            results.append(result)
        except Exception as error:
            print(f"FAILED {path_b.name}: {error}")
            results.append({
                "case": path_b.name,
                "status": "FAILED",
                "error": str(error),
            })

    csv_path = OUTPUT_DIR / "cross_correlation_results.csv"

    columns = [
        "case",
        "camera_a_fps",
        "camera_b_fps",
        "camera_a_frames",
        "camera_b_frames",
        "camera_a_duration_seconds",
        "camera_b_duration_seconds",
        "sample_fps",
        "sampled_frames_a",
        "sampled_frames_b",
        "estimated_offset_seconds",
        "best_correlation",
        "second_peak_correlation",
        "confidence_heuristic",
        "overlap_samples",
        "status",
        "output_video",
        "output_frames",
        "error",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    processed = sum(
        row.get("status") in ("ESTIMATED", "LOW_CONFIDENCE")
        for row in results
    )

    print("\n" + "=" * 72)
    print("CROSS-CORRELATION PROCESSING COMPLETE")
    print("=" * 72)
    print(f"Videos found: {len(camera_b_videos)}")
    print(f"Processed: {processed}")
    print(f"Failed: {len(camera_b_videos) - processed}")
    print(f"CSV report: {csv_path.resolve()}")
    print(f"Output folder: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
