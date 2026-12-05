"""
Farneback Optical-Flow Visual Synchronization
=============================================
Estimates the relative offset between dataset.mp4 (Camera A) and every
MP4 in edge_case_videos/ (Camera B) using visual motion, not MP4 PTS.

Install: pip install opencv-python numpy
Run:     python farneback_optical_flow_sync.py

Outputs: results/farneback/*_farneback_split.mp4
         results/farneback/farneback_results.csv

Positive offset means Camera B started later than Camera A.
This version estimates one global constant offset per video.
"""

# SHARED OFFSET CONVENTION:
# offset_seconds = Camera B start time - Camera A start time.
# Positive => Camera B started later; align with time_B = time_A - offset.


import csv
from pathlib import Path

import cv2
import numpy as np


# ---------------------------- CONFIG ----------------------------

CAMERA_A = Path("dataset.mp4")
CAMERA_B_DIR = Path("edge_case_videos")
OUTPUT_DIR = Path("results") / "farneback"

SAMPLE_FPS = 10.0                 # 100 ms lag-search resolution
WIDTH, HEIGHT = 320, 180
CROP_TOP_FRACTION = 0.12          # Ignore synthetic title strip
MAX_OFFSET_SECONDS = 120.0
MIN_OVERLAP_SECONDS = 2.0
MIN_CORRELATION = 0.20
ACTIVE_FLOW_THRESHOLD = 0.5       # Flow pixels per sampled interval
FOURCC = "mp4v"

# Farneback dense optical-flow parameters.
FB_PYR_SCALE = 0.5
FB_LEVELS = 3
FB_WINSIZE = 15
FB_ITERATIONS = 3
FB_POLY_N = 5
FB_POLY_SIGMA = 1.2
FB_FLAGS = 0


# ----------------------- VIDEO INPUT HELPERS --------------------

def video_info(path):
    """Get nominal FPS and frame count. No PTS timestamps are read."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0:
        raise RuntimeError(f"Invalid FPS: {path}")
    return {
        "fps": fps,
        "frames": count,
        "width": width,
        "height": height,
        "duration": count / fps if count else 0.0,
    }


def prepare_gray(frame):
    """Crop title strip, resize and convert a frame to grayscale."""
    crop_y = int(frame.shape[0] * CROP_TOP_FRACTION)
    if crop_y < frame.shape[0] - 10:
        frame = frame[crop_y:, :]
    frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def sample_video(path, fps):
    """
    Sample decoded frames at SAMPLE_FPS.
    Local times are calculated from frame index / nominal FPS.
    Camera timestamps and MP4 PTS are not used.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    frames, times = [], []
    interval = 1.0 / SAMPLE_FPS
    next_time = 0.0
    frame_index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        local_time = frame_index / fps
        if local_time + 1e-9 >= next_time:
            frames.append(prepare_gray(frame))
            times.append(local_time)
            next_time += interval
        frame_index += 1

    cap.release()
    return frames, np.asarray(times, dtype=np.float64)


# ----------------------- OPTICAL FLOW ---------------------------

def farneback_motion_features(frames):
    """
    Calculate dense flow between each consecutive sampled frame.

    Farneback returns a vector (u, v) for each pixel.
    Magnitude = sqrt(u^2 + v^2).

    For every frame pair, record:
      - mean flow magnitude
      - 90th percentile flow magnitude
      - proportion of pixels above the active-motion threshold
    """
    if len(frames) < 2:
        return np.empty((0, 3), dtype=np.float32)

    features = []
    previous = frames[0]

    for current in frames[1:]:
        flow = cv2.calcOpticalFlowFarneback(
            previous,
            current,
            None,
            FB_PYR_SCALE,
            FB_LEVELS,
            FB_WINSIZE,
            FB_ITERATIONS,
            FB_POLY_N,
            FB_POLY_SIGMA,
            FB_FLAGS,
        )

        magnitude, _ = cv2.cartToPolar(
            flow[..., 0], flow[..., 1], angleInDegrees=False
        )

        features.append([
            float(np.mean(magnitude)),
            float(np.percentile(magnitude, 90)),
            float(np.mean(magnitude > ACTIVE_FLOW_THRESHOLD)),
        ])
        previous = current

    return np.asarray(features, dtype=np.float32)


# ----------------------- MOTION SIGNAL --------------------------

def robust_zscore(values):
    """Robustly normalize a signal using median and MAD."""
    values = np.asarray(values, dtype=np.float64)
    median = np.median(values)
    mad = np.median(np.abs(values - median))

    if mad > 1e-8:
        return (values - median) / (1.4826 * mad)

    std = np.std(values)
    if std > 1e-8:
        return (values - np.mean(values)) / std
    return np.zeros_like(values)


def build_motion_signal(features):
    """
    Combine normalized Farneback motion measurements into one signal.
    Magnitude is useful across mirrored views; the active ratio adds
    another measure of how much of the image is moving.
    """
    if len(features) == 0:
        return np.empty(0, dtype=np.float64)

    channels = [
        robust_zscore(features[:, 0]),
        robust_zscore(features[:, 1]),
        robust_zscore(features[:, 2]),
    ]
    return robust_zscore(np.mean(np.vstack(channels), axis=0))


# ----------------------- LAG ESTIMATION -------------------------

def correlation_at_lag(a, b, lag):
    """
    Positive offset compares A[offset:] with B[0:].
    Negative offset compares A[0:] with B[-offset:].

    Offset is Camera B start time minus Camera A start time.
    """
    if lag >= 0:
        start_a = lag
        length = min(len(a) - start_a, len(b))
        if length <= 2:
            return None, 0
        x, y = a[start_a:start_a + length], b[:length]
    else:
        start_b = -lag
        length = min(len(a), len(b) - start_b)
        if length <= 2:
            return None, 0
        x, y = a[:length], b[start_b:start_b + length]

    x = x - np.mean(x)
    y = y - np.mean(y)
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    if denominator < 1e-10:
        return None, length
    return float(np.dot(x, y) / denominator), length


def estimate_offset(signal_a, signal_b):
    """Find the temporal lag with the strongest normalized correlation."""
    if len(signal_a) < 3 or len(signal_b) < 3:
        return None

    max_lag = int(round(MAX_OFFSET_SECONDS * SAMPLE_FPS))
    min_overlap = max(3, int(round(MIN_OVERLAP_SECONDS * SAMPLE_FPS)))
    candidates = []

    for lag in range(-max_lag, max_lag + 1):
        corr, overlap = correlation_at_lag(signal_a, signal_b, lag)
        if corr is None or overlap < min_overlap:
            continue
        candidates.append({
            "correlation": corr,
            "lag": lag,
            "offset": lag / SAMPLE_FPS,
            "overlap": overlap,
        })

    if not candidates:
        return None

    candidates.sort(key=lambda x: x["correlation"], reverse=True)
    best = candidates[0]

    # Ignore nearby samples around the winning peak when finding a
    # competing peak; adjacent lags often belong to the same broad peak.
    alternatives = [
        item["correlation"] for item in candidates[1:]
        if abs(item["offset"] - best["offset"]) >= 0.5
    ]
    second = max(alternatives) if alternatives else 0.0

    confidence = max(0.0, best["correlation"]) * (
        1.0 + max(0.0, best["correlation"] - second)
    )
    status = (
        "ESTIMATED"
        if best["correlation"] >= MIN_CORRELATION
        else "LOW_CONFIDENCE"
    )

    return {
        "offset": best["offset"],
        "correlation": best["correlation"],
        "second_peak": second,
        "confidence": confidence,
        "overlap_samples": best["overlap"],
        "status": status,
    }


# ----------------------- OUTPUT VIDEO ---------------------------

def render_split(path_a, path_b, info_a, info_b, offset, output_path):
    """
    Render the overlap using the estimated offset.
    offset = Camera B start time - Camera A start time.
    B local time = A local time - offset.
    """
    cap_a = cv2.VideoCapture(str(path_a))
    cap_b = cv2.VideoCapture(str(path_b))
    if not cap_a.isOpened() or not cap_b.isOpened():
        cap_a.release()
        cap_b.release()
        raise RuntimeError("Cannot reopen videos for output rendering.")

    start_a = max(0.0, offset)
    end_a = min(info_a["duration"], offset + info_b["duration"])
    if end_a <= start_a:
        cap_a.release()
        cap_b.release()
        raise RuntimeError("Estimated offset gives no overlapping interval.")

    output_fps = info_a["fps"]
    frame_total = int((end_a - start_a) * output_fps)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*FOURCC),
        output_fps,
        (WIDTH * 2, HEIGHT),
    )
    if not writer.isOpened():
        cap_a.release()
        cap_b.release()
        raise RuntimeError(f"Cannot create output: {output_path}")

    written = 0
    for n in range(frame_total):
        time_a = start_a + n / output_fps
        time_b = time_a - offset
        index_a = int(round(time_a * info_a["fps"]))
        index_b = int(round(time_b * info_b["fps"]))

        cap_a.set(cv2.CAP_PROP_POS_FRAMES, index_a)
        cap_b.set(cv2.CAP_PROP_POS_FRAMES, index_b)
        ok_a, frame_a = cap_a.read()
        ok_b, frame_b = cap_b.read()
        if not ok_a or not ok_b:
            break

        gray_a = prepare_gray(frame_a)
        gray_b = prepare_gray(frame_b)
        view_a = cv2.cvtColor(gray_a, cv2.COLOR_GRAY2BGR)
        view_b = cv2.cvtColor(gray_b, cv2.COLOR_GRAY2BGR)

        cv2.putText(view_a, "CAMERA A", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(view_b, "CAMERA B", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2)
        writer.write(np.hstack((view_a, view_b)))
        written += 1

    writer.release()
    cap_a.release()
    cap_b.release()
    return written


# ----------------------- PROCESS ONE CASE -----------------------

def process_case(path_a, path_b, info_a, number):
    print("\\n" + "=" * 68)
    print(f"[{number}] {path_b.name}")
    print("=" * 68)

    info_b = video_info(path_b)

    print("Sampling Camera A and Camera B...")
    frames_a, _ = sample_video(path_a, info_a["fps"])
    frames_b, _ = sample_video(path_b, info_b["fps"])
    print(f"Sampled frames: A={len(frames_a)}, B={len(frames_b)}")

    print("Calculating dense Farneback optical flow for Camera A...")
    features_a = farneback_motion_features(frames_a)
    print("Calculating dense Farneback optical flow for Camera B...")
    features_b = farneback_motion_features(frames_b)

    signal_a = build_motion_signal(features_a)
    signal_b = build_motion_signal(features_b)

    print("Cross-correlating optical-flow motion signals...")
    estimate = estimate_offset(signal_a, signal_b)
    if estimate is None:
        estimate = {
            "offset": 0.0,
            "correlation": 0.0,
            "second_peak": 0.0,
            "confidence": 0.0,
            "overlap_samples": 0,
            "status": "FAILED",
        }

    output_path = OUTPUT_DIR / f"{path_b.stem}_farneback_split.mp4"
    render_offset = estimate["offset"]

    try:
        written = render_split(
            path_a, path_b, info_a, info_b, render_offset, output_path
        )
    except Exception as error:
        print(f"Estimated-offset render failed: {error}")
        print("Creating zero-offset diagnostic video instead.")
        render_offset = 0.0
        written = render_split(
            path_a, path_b, info_a, info_b, render_offset, output_path
        )

    print(f"Estimated offset (B relative to A): {estimate['offset']:+.3f} s")
    print(f"Best correlation: {estimate['correlation']:.5f}")
    print(f"Second peak: {estimate['second_peak']:.5f}")
    print(f"Confidence heuristic: {estimate['confidence']:.5f}")
    print(f"Status: {estimate['status']}")
    print(f"Saved: {output_path}")

    return {
        "case": path_b.name,
        "camera_a_fps": info_a["fps"],
        "camera_b_fps": info_b["fps"],
        "camera_a_frames": info_a["frames"],
        "camera_b_frames": info_b["frames"],
        "camera_a_duration_seconds": info_a["duration"],
        "camera_b_duration_seconds": info_b["duration"],
        "sample_fps": SAMPLE_FPS,
        "sampled_frames_a": len(frames_a),
        "sampled_frames_b": len(frames_b),
        "estimated_offset_seconds": estimate["offset"],
        "best_correlation": estimate["correlation"],
        "second_peak_correlation": estimate["second_peak"],
        "confidence_heuristic": estimate["confidence"],
        "overlap_samples": estimate["overlap_samples"],
        "status": estimate["status"],
        "output_video": str(output_path),
        "output_frames": written,
    }


# ----------------------- MAIN: ALL CASES ------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CAMERA_A.exists():
        raise FileNotFoundError(f"Camera A not found: {CAMERA_A.resolve()}")
    if not CAMERA_B_DIR.exists():
        raise FileNotFoundError(f"Camera B folder not found: {CAMERA_B_DIR.resolve()}")

    cases = sorted(CAMERA_B_DIR.glob("*.mp4"))
    if not cases:
        raise FileNotFoundError(f"No MP4 files in {CAMERA_B_DIR.resolve()}")

    info_a = video_info(CAMERA_A)
    print("=" * 68)
    print("FARNEBACK OPTICAL-FLOW VISUAL SYNCHRONIZATION")
    print("=" * 68)
    print(f"Camera A: {CAMERA_A}")
    print(f"Camera B cases: {len(cases)}")
    print(f"Camera A FPS: {info_a['fps']:.3f}")
    print(f"Sampling: {SAMPLE_FPS} Hz; lag step: {1 / SAMPLE_FPS:.3f} s")
    print("Offset estimation: visual optical flow; no camera PTS used.")

    results = []
    for number, path_b in enumerate(cases, start=1):
        try:
            results.append(process_case(CAMERA_A, path_b, info_a, number))
        except Exception as error:
            print(f"FAILED {path_b.name}: {error}")
            results.append({
                "case": path_b.name,
                "status": "FAILED",
                "error": str(error),
            })

    csv_path = OUTPUT_DIR / "farneback_results.csv"
    columns = [
        "case", "camera_a_fps", "camera_b_fps",
        "camera_a_frames", "camera_b_frames",
        "camera_a_duration_seconds", "camera_b_duration_seconds",
        "sample_fps", "sampled_frames_a", "sampled_frames_b",
        "estimated_offset_seconds", "best_correlation",
        "second_peak_correlation", "confidence_heuristic",
        "overlap_samples", "status", "output_video", "output_frames",
        "error",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    succeeded = sum(r.get("status") in ("ESTIMATED", "LOW_CONFIDENCE") for r in results)
    print("\\n" + "=" * 68)
    print("FARNEBACK PROCESSING COMPLETE")
    print("=" * 68)
    print(f"Videos found: {len(cases)}")
    print(f"Processed: {succeeded}")
    print(f"Failed: {len(cases) - succeeded}")
    print(f"CSV report: {csv_path.resolve()}")
    print(f"Output folder: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
