"""
LVLUP Algorithm 2: Frame-difference motion signal + normalized cross-correlation.

Install:
    pip install opencv-python numpy

Expected layout:
    Synchronisation/
      dataset.mp4
      edge_case_videos/*.mp4
      frame_difference_sync.py

Run:
    python frame_difference_sync.py

Offset convention:
    Positive offset => Camera B starts later than Camera A.
    Negative offset => Camera B starts earlier than Camera A.

This algorithm uses visual motion patterns, not shared timestamps.
It estimates one constant offset. It does not yet correct time-varying clock drift.
"""

# SHARED OFFSET CONVENTION:
# offset_seconds = Camera B start time - Camera A start time.
# Positive => Camera B started later; align with time_B = time_A - offset.


from pathlib import Path
import csv
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
CAMERA_A = ROOT / "dataset.mp4"
CAMERA_B_DIR = ROOT / "edge_case_videos"
OUT_DIR = ROOT / "results" / "frame_difference"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Analysis settings
ANALYSIS_SIZE = (160, 90)
CROP_TOP_FRACTION = 0.12       # Reduce interference from burned-in case labels
SIGNAL_RATE = 30.0             # Motion-signal samples per second (~33 ms resolution)
MAX_OFFSET_SECONDS = 120.0     # Search positive and negative offsets
MIN_OVERLAP_SECONDS = 2.0
MIN_CONFIDENCE = 0.15
OUTPUT_CODEC = "mp4v"


def read_video(path):
    """Decode a video and return its frames and FPS."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS: {path.name}")

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if len(frames) < 3:
        raise RuntimeError(f"Not enough frames: {path.name}")
    return frames, float(fps)


def prepare_gray(frame):
    """Convert to grayscale, resize, and crop the top annotation strip."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA)
    crop_y = int(gray.shape[0] * CROP_TOP_FRACTION)
    return gray[crop_y:, :]


def extract_motion_signal(frames, fps):
    """
    Calculate mean absolute pixel difference for every consecutive frame pair.

    Large values indicate more visual change; small values indicate less change.
    The resulting one-dimensional signal represents motion activity over time.
    """
    previous = prepare_gray(frames[0])
    values = []
    times = []

    for index in range(1, len(frames)):
        current = prepare_gray(frames[index])
        difference = cv2.absdiff(current, previous)
        values.append(float(np.mean(difference)))
        times.append(index / fps)
        previous = current

    return np.asarray(values, dtype=np.float64), np.asarray(times, dtype=np.float64)


def resample_signal(signal, times, sample_rate):
    """Interpolate a motion signal onto a uniform time grid."""
    step = 1.0 / sample_rate
    grid = np.arange(times[0], times[-1] + step * 0.25, step)
    return np.interp(grid, times, signal), grid


def normalize(values):
    """Zero-center and scale a signal so brightness/magnitude differences matter less."""
    values = np.asarray(values, dtype=np.float64)
    std = np.std(values)
    if std < 1e-9:
        return np.zeros_like(values)
    return (values - np.mean(values)) / std


def score_lag(signal_a, signal_b, lag, min_overlap):
    """
    Pearson correlation over the overlapping part for one lag.

    Positive lag k compares A[k:] with B[:].
    Therefore positive lag means B's start is later than A's start.
    """
    if lag >= 0:
        start_a, start_b = lag, 0
    else:
        start_a, start_b = 0, -lag

    overlap = min(len(signal_a) - start_a, len(signal_b) - start_b)
    if overlap < min_overlap:
        return None

    a = signal_a[start_a:start_a + overlap]
    b = signal_b[start_b:start_b + overlap]
    a = a - np.mean(a)
    b = b - np.mean(b)

    denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
    if denom < 1e-10:
        return None
    return float(np.sum(a * b) / denom)


def estimate_offset(signal_a, signal_b):
    """
    Find the lag with the strongest normalized cross-correlation.

    Returns offset seconds and the best Pearson correlation score.
    """
    a = normalize(signal_a)
    b = normalize(signal_b)

    max_lag = int(round(MAX_OFFSET_SECONDS * SIGNAL_RATE))
    min_overlap = int(round(MIN_OVERLAP_SECONDS * SIGNAL_RATE))

    best_lag = None
    best_score = -float("inf")

    for lag in range(-max_lag, max_lag + 1):
        score = score_lag(a, b, lag, min_overlap)
        if score is not None and score > best_score:
            best_lag, best_score = lag, score

    if best_lag is None:
        raise RuntimeError("No valid lag: insufficient overlap or unusable motion signals.")

    return best_lag / SIGNAL_RATE, best_score, best_lag


def resize_height(frame, height):
    """Resize a frame to a target height while preserving aspect ratio."""
    h, w = frame.shape[:2]
    if h == height:
        return frame
    return cv2.resize(frame, (int(round(w * height / h)), height))


def add_label(frame, text):
    """Burn a camera/frame label into an output frame."""
    result = frame.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(result, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def create_split_video(frames_a, fps_a, frames_b, fps_b, offset, output_path):
    """
    Align frame indices using the estimated constant offset and write side-by-side MP4.

    Relative frame times:
        A_time = A_index / fps_a
        B_time_on_A_timeline = offset + B_index / fps_b

    For each A frame in the overlap, choose the nearest B frame in time.
    """
    duration_a = (len(frames_a) - 1) / fps_a
    duration_b = (len(frames_b) - 1) / fps_b

    overlap_start = max(0.0, offset)
    overlap_end = min(duration_a, offset + duration_b)
    if overlap_end <= overlap_start:
        raise RuntimeError("Estimated offset gives no overlapping video interval.")

    first_a = max(0, int(np.ceil(overlap_start * fps_a)))
    last_a = min(len(frames_a) - 1, int(np.floor(overlap_end * fps_a)))

    first_b_time = first_a / fps_a - offset
    first_b = int(round(first_b_time * fps_b))
    first_b = max(0, min(first_b, len(frames_b) - 1))

    height = max(frames_a[first_a].shape[0], frames_b[first_b].shape[0])
    a0 = resize_height(frames_a[first_a], height)
    b0 = resize_height(frames_b[first_b], height)
    width = a0.shape[1] + b0.shape[1]

    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*OUTPUT_CODEC),
        fps_a, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")

    count = 0
    for ai in range(first_a, last_a + 1):
        a_time = ai / fps_a
        b_time = a_time - offset
        bi = int(round(b_time * fps_b))
        if bi < 0 or bi >= len(frames_b):
            continue

        fa = resize_height(frames_a[ai], height)
        fb = resize_height(frames_b[bi], height)
        fa = add_label(fa, f"CAMERA A | frame {ai}")
        fb = add_label(fb, f"CAMERA B | frame {bi}")
        writer.write(np.hstack((fa, fb)))
        count += 1

    writer.release()
    return count, overlap_start, overlap_end


def process_case(frames_a, fps_a, path_b):
    """Estimate one Camera B offset and generate its synchronized split-screen video."""
    frames_b, fps_b = read_video(path_b)

    # Build motion activity signals independently for the two videos.
    sig_a, time_a = extract_motion_signal(frames_a, fps_a)
    sig_b, time_b = extract_motion_signal(frames_b, fps_b)

    # Use a common sampling rate so different video FPS values can be compared.
    sig_a, _ = resample_signal(sig_a, time_a, SIGNAL_RATE)
    sig_b, _ = resample_signal(sig_b, time_b, SIGNAL_RATE)

    # Estimate offset from the strongest motion-pattern correlation.
    offset, confidence, lag = estimate_offset(sig_a, sig_b)

    output_path = OUT_DIR / f"{path_b.stem}_frame_difference_split.mp4"
    matched, overlap_start, overlap_end = create_split_video(
        frames_a, fps_a, frames_b, fps_b, offset, output_path
    )

    expected = max(1, int(round((overlap_end - overlap_start) * fps_a)) + 1)
    coverage = min(100.0, 100.0 * matched / expected)
    status = "ESTIMATED" if confidence >= MIN_CONFIDENCE else "LOW_CONFIDENCE"

    return {
        "case": path_b.name,
        "camera_a_fps": fps_a,
        "camera_b_fps": fps_b,
        "estimated_offset_seconds": offset,
        "estimated_offset_ms": offset * 1000.0,
        "correlation_confidence": confidence,
        "lag_samples": lag,
        "signal_sample_rate": SIGNAL_RATE,
        "matched_output_frames": matched,
        "coverage_percent": coverage,
        "output_video": str(output_path),
        "status": status,
    }


def main():
    """Run the algorithm independently on every MP4 in edge_case_videos."""
    print("=" * 68)
    print("LVLUP ALGORITHM 2: FRAME DIFFERENCE + CROSS-CORRELATION")
    print("=" * 68)

    if not CAMERA_A.exists():
        raise FileNotFoundError(f"Camera A video not found: {CAMERA_A}")
    if not CAMERA_B_DIR.exists():
        raise FileNotFoundError(f"Camera B folder not found: {CAMERA_B_DIR}")

    print("Loading Camera A reference...")
    frames_a, fps_a = read_video(CAMERA_A)
    print(f"Camera A frames: {len(frames_a)}")
    print(f"Camera A FPS: {fps_a:.3f}")

    cases = sorted(CAMERA_B_DIR.glob("*.mp4"))
    print(f"Camera B cases found: {len(cases)}")

    results = []
    for path_b in cases:
        print(f"Processing {path_b.name} ...")
        try:
            row = process_case(frames_a, fps_a, path_b)
            results.append(row)
            print(
                f"Offset={row['estimated_offset_ms']:.2f} ms | "
                f"Correlation={row['correlation_confidence']:.4f} | "
                f"Coverage={row['coverage_percent']:.1f}% | "
                f"{row['status']}"
            )
        except Exception as exc:
            print(f"FAILED: {exc}")
            results.append({
                "case": path_b.name,
                "status": "FAILED",
                "error": str(exc),
            })

    columns = [
        "case", "camera_a_fps", "camera_b_fps",
        "estimated_offset_seconds", "estimated_offset_ms",
        "correlation_confidence", "lag_samples", "signal_sample_rate",
        "matched_output_frames", "coverage_percent", "output_video",
        "status", "error"
    ]
    csv_path = OUT_DIR / "frame_difference_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    estimated = sum(r.get("status") in ("ESTIMATED", "LOW_CONFIDENCE") for r in results)
    good = sum(r.get("status") == "ESTIMATED" for r in results)

    print("\\n" + "=" * 68)
    print("FRAME-DIFFERENCE ALGORITHM FINISHED")
    print(f"Cases discovered: {len(cases)}")
    print(f"Cases with an offset estimate: {estimated}")
    print(f"Cases above confidence threshold: {good}")
    print(f"CSV report: {csv_path}")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    main()
