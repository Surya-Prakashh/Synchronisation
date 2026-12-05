"""
IDENTIFIABLE VISUAL EVENT MATCHING SYNCHRONIZATION
=================================================

Purpose
-------
Estimate the temporal offset between:
    Camera A: dataset.mp4
    Camera B: each MP4 inside edge_case_videos/

This algorithm detects distinctive visual activity events in each video,
describes each event using its surrounding visual-change pattern, matches
events between videos, and estimates the time offset from consistent matches.

IMPORTANT INTERPRETATION
-----------------------
This implementation detects candidate visual events automatically using
image-derived signals (motion/change peaks). It does NOT semantically know
that an event is specifically a tennis serve, racket-ball contact, or bounce.
Those semantic event labels would require a trained detector or manual labels.

No MP4 PTS or camera capture timestamps are used to estimate the offset.
FPS is used only to convert decoded frame positions to local elapsed seconds.

Install:
    pip install opencv-python numpy

Run:
    python identifiable_event_sync.py

Expected folder structure:
    Synchronisation/
        dataset.mp4
        edge_case_videos/
            01_....mp4
            ...
        identifiable_event_sync.py

Outputs:
    results/identifiable_events/
        <case>_event_matching_split.mp4
        identifiable_event_matches.csv
        event_matching_results.csv

Positive offset means Camera B started later than Camera A.
This version estimates one global constant offset. It does not correct drift.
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
OUTPUT_DIR = Path("results") / "identifiable_events"

SAMPLE_FPS = 10.0
ANALYSIS_WIDTH = 320
ANALYSIS_HEIGHT = 180
CROP_TOP_FRACTION = 0.12

# Event detector tuning.
MIN_EVENT_GAP_SECONDS = 0.35
PEAK_THRESHOLD_MAD = 1.25
MIN_EVENT_STRENGTH = 0.20
MAX_EVENTS_PER_VIDEO = 500

# Event descriptor settings.
DESCRIPTOR_RADIUS_SECONDS = 0.60
DESCRIPTOR_SAMPLES = 7

# Matching thresholds.
MAX_DESCRIPTOR_DISTANCE = 0.85
MUTUAL_MATCH_ONLY = True
MIN_MATCHED_EVENTS = 3

# Offset search / robust consensus.
MAX_OFFSET_SECONDS = 120.0
RANSAC_TOLERANCE_SECONDS = 0.25
RANSAC_ITERATIONS = 1000
RANDOM_SEED = 42

# Rendering.
OUTPUT_FOURCC = "mp4v"


# ============================================================
# 2. VIDEO INPUT
# ============================================================

def get_video_info(path):
    """Read nominal FPS and frame count using OpenCV; no PTS is read."""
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
    """Crop synthetic title strip and resize to a fixed analysis size."""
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
    Decode and sample frames at SAMPLE_FPS.
    Local times are frame_index / nominal FPS, not media PTS.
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
# 3. EXTRACT VISUAL ACTIVITY FEATURES
# ============================================================

def robust_zscore(values):
    """Robust standardization using median and median absolute deviation."""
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


def extract_transition_features(frames):
    """
    For every pair of consecutive sampled frames calculate:
      - mean grayscale frame difference
      - mean dense Farneback flow magnitude
      - edge-map change ratio
      - HSV histogram distance

    Returns an N x 4 feature array, one row per frame transition.
    """
    if len(frames) < 2:
        return np.empty((0, 4), dtype=np.float32)

    features = []

    previous_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    previous_edges = cv2.Canny(previous_gray, 60, 150)
    previous_hsv = cv2.cvtColor(frames[0], cv2.COLOR_BGR2HSV)
    previous_hist = cv2.calcHist(
        [previous_hsv], [0, 1, 2], None,
        [16, 8, 8], [0, 180, 0, 256, 0, 256]
    )
    cv2.normalize(previous_hist, previous_hist, 1.0, 0, cv2.NORM_L1)

    for frame in frames[1:]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 150)

        frame_diff = cv2.absdiff(previous_gray, gray)
        frame_energy = float(np.mean(frame_diff) / 255.0)

        flow = cv2.calcOpticalFlowFarneback(
            previous_gray, gray, None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )
        magnitude, _ = cv2.cartToPolar(
            flow[..., 0], flow[..., 1], angleInDegrees=False
        )
        flow_mean = float(np.mean(magnitude))
        flow_p90 = float(np.percentile(magnitude, 90))

        edge_diff = cv2.absdiff(previous_edges, edges)
        edge_energy = float(np.mean(edge_diff) / 255.0)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv], [0, 1, 2], None,
            [16, 8, 8], [0, 180, 0, 256, 0, 256]
        )
        cv2.normalize(hist, hist, 1.0, 0, cv2.NORM_L1)
        hist_distance = float(
            cv2.compareHist(
                previous_hist, hist, cv2.HISTCMP_BHATTACHARYYA
            )
        )

        features.append([
            frame_energy,
            flow_mean,
            flow_p90,
            0.5 * edge_energy + 0.5 * hist_distance,
        ])

        previous_gray = gray
        previous_edges = edges
        previous_hist = hist

    return np.asarray(features, dtype=np.float32)


def build_activity_signal(features):
    """Combine normalized visual feature channels into an activity signal."""
    if len(features) == 0:
        return np.empty(0, dtype=np.float64)

    normalized = [
        robust_zscore(features[:, column])
        for column in range(features.shape[1])
    ]
    signal = np.mean(np.vstack(normalized), axis=0)
    return robust_zscore(signal)


# ============================================================
# 4. DETECT CANDIDATE VISUAL EVENTS
# ============================================================

def detect_events(activity_signal):
    """
    Detect local activity peaks as candidate visual events.

    Event time corresponds to the transition midpoint. A candidate must:
      - be a local maximum,
      - exceed a robust threshold,
      - be separated from the previous event by MIN_EVENT_GAP_SECONDS.

    These are visual activity events, not semantic tennis-event labels.
    """
    if len(activity_signal) < 3:
        return np.empty(0, dtype=np.int32)

    median = float(np.median(activity_signal))
    mad = float(np.median(np.abs(activity_signal - median)))
    threshold = median + PEAK_THRESHOLD_MAD * max(mad, 1e-6)
    threshold = max(threshold, MIN_EVENT_STRENGTH)

    min_gap = max(1, int(round(MIN_EVENT_GAP_SECONDS * SAMPLE_FPS)))
    candidates = []

    for index in range(1, len(activity_signal) - 1):
        value = activity_signal[index]
        if (
            value >= threshold
            and value >= activity_signal[index - 1]
            and value > activity_signal[index + 1]
        ):
            candidates.append(index)

    # Non-maximum suppression: if peaks are too close, keep the stronger one.
    selected = []
    for index in candidates:
        if not selected or index - selected[-1] >= min_gap:
            selected.append(index)
        elif activity_signal[index] > activity_signal[selected[-1]]:
            selected[-1] = index

    if len(selected) > MAX_EVENTS_PER_VIDEO:
        selected = sorted(
            selected,
            key=lambda idx: activity_signal[idx],
            reverse=True,
        )[:MAX_EVENTS_PER_VIDEO]
        selected.sort()

    return np.asarray(selected, dtype=np.int32)


# ============================================================
# 5. DESCRIBE EACH EVENT BY ITS TEMPORAL CONTEXT
# ============================================================

def describe_events(event_indices, features, activity_signal):
    """
    Build a descriptor for each event from a short temporal neighbourhood.

    Descriptor contains:
      - normalized transition-feature values at the event,
      - local activity profile sampled before/after the event.

    This allows matching an event by its surrounding visual pattern rather
    than relying only on the peak's absolute strength.
    """
    if len(event_indices) == 0:
        return np.empty((0, features.shape[1] + DESCRIPTOR_SAMPLES),
                        dtype=np.float64)

    normalized_features = np.column_stack([
        robust_zscore(features[:, column])
        for column in range(features.shape[1])
    ])

    radius = max(
        1,
        int(round(DESCRIPTOR_RADIUS_SECONDS * SAMPLE_FPS))
    )
    offsets = np.linspace(
        -radius, radius, DESCRIPTOR_SAMPLES
    ).round().astype(int)

    descriptors = []

    for event_index in event_indices:
        feature_index = min(event_index, len(normalized_features) - 1)
        base = normalized_features[feature_index]

        local_profile = []
        for offset in offsets:
            sample_index = int(np.clip(
                event_index + offset,
                0,
                len(activity_signal) - 1,
            ))
            local_profile.append(activity_signal[sample_index])

        descriptor = np.concatenate([
            base,
            np.asarray(local_profile, dtype=np.float64),
        ])
        descriptors.append(descriptor)

    descriptors = np.asarray(descriptors, dtype=np.float64)

    # Normalize each descriptor to unit length for cosine distance.
    norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
    descriptors = descriptors / np.maximum(norms, 1e-9)

    return descriptors


# ============================================================
# 6. MATCH EVENTS BETWEEN CAMERA A AND CAMERA B
# ============================================================

def cosine_distance_matrix(descriptors_a, descriptors_b):
    """Compute all pairwise cosine distances between event descriptors."""
    if len(descriptors_a) == 0 or len(descriptors_b) == 0:
        return np.empty((len(descriptors_a), len(descriptors_b)))

    similarity = np.clip(
        descriptors_a @ descriptors_b.T,
        -1.0,
        1.0,
    )
    return 1.0 - similarity


def match_events(descriptors_a, descriptors_b, times_a, times_b):
    """
    Match event descriptors using nearest cosine distance.

    Optional mutual-nearest-neighbour filtering reduces one-to-many matches.
    Returns candidate pairs (time_A, time_B, descriptor_distance).
    """
    distances = cosine_distance_matrix(descriptors_a, descriptors_b)

    if distances.size == 0:
        return []

    nearest_b = np.argmin(distances, axis=1)
    nearest_a = np.argmin(distances, axis=0)

    matches = []

    for index_a, index_b in enumerate(nearest_b):
        distance = float(distances[index_a, index_b])

        if distance > MAX_DESCRIPTOR_DISTANCE:
            continue

        if MUTUAL_MATCH_ONLY and nearest_a[index_b] != index_a:
            continue

        # Transition index i corresponds approximately to the midpoint
        # between sampled frame i and sampled frame i+1.
        time_a = float(times_a[min(index_a, len(times_a) - 1)])
        time_b = float(times_b[min(index_b, len(times_b) - 1)])

        matches.append((time_a, time_b, distance))

    return matches


# ============================================================
# 7. ROBUST OFFSET ESTIMATION FROM MATCHED EVENTS
# ============================================================

def estimate_offset_ransac(matches):
    """
    Estimate offset from event matches using robust consensus.

    Each match proposes:
        offset = Camera B start time - Camera A start time
               = time_A - time_B

    Matching local times satisfy time_B = time_A - offset.
    RANSAC finds the offset supported by the largest number of event pairs.
    This version assumes a constant offset (slope fixed to 1).
    """
    if len(matches) < MIN_MATCHED_EVENTS:
        return None

    offsets = np.asarray(
        [time_a - time_b for time_a, time_b, _ in matches],
        dtype=np.float64,
    )
    distances = np.asarray(
        [distance for _, _, distance in matches],
        dtype=np.float64,
    )

    valid = np.abs(offsets) <= MAX_OFFSET_SECONDS
    offsets = offsets[valid]
    distances = distances[valid]

    if len(offsets) < MIN_MATCHED_EVENTS:
        return None

    rng = np.random.default_rng(RANDOM_SEED)
    best_inliers = np.zeros(len(offsets), dtype=bool)

    # A one-parameter RANSAC model: candidate offset is proposed by one
    # event pair; count other pairs within the temporal tolerance.
    for _ in range(RANSAC_ITERATIONS):
        candidate = float(rng.choice(offsets))
        inliers = np.abs(offsets - candidate) <= RANSAC_TOLERANCE_SECONDS

        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    if best_inliers.sum() < MIN_MATCHED_EVENTS:
        return None

    # Refine offset using median of consensus event offsets.
    refined_offset = float(np.median(offsets[best_inliers]))
    final_inliers = (
        np.abs(offsets - refined_offset) <= RANSAC_TOLERANCE_SECONDS
    )

    if final_inliers.sum() < MIN_MATCHED_EVENTS:
        return None

    inlier_count = int(final_inliers.sum())
    inlier_ratio = float(inlier_count / len(offsets))
    mean_distance = float(np.mean(distances[final_inliers]))

    # Heuristic confidence combines inlier proportion and descriptor quality.
    descriptor_quality = max(0.0, 1.0 - mean_distance)
    confidence = inlier_ratio * descriptor_quality

    status = "ESTIMATED" if inlier_count >= MIN_MATCHED_EVENTS else "LOW_CONFIDENCE"

    return {
        "offset_seconds": refined_offset,
        "matched_event_pairs": int(len(offsets)),
        "inlier_event_pairs": inlier_count,
        "inlier_ratio": inlier_ratio,
        "mean_descriptor_distance": mean_distance,
        "confidence_heuristic": confidence,
        "status": status,
        "inlier_mask": final_inliers,
        "offsets": offsets,
    }


# ============================================================
# 8. RENDER SIDE-BY-SIDE SYNCHRONIZED VIDEO
# ============================================================

def render_split_video(path_a, path_b, info_a, info_b, offset, output_path):
    """Render the overlapping timeline using the estimated offset."""
    cap_a = cv2.VideoCapture(str(path_a))
    cap_b = cv2.VideoCapture(str(path_b))

    if not cap_a.isOpened() or not cap_b.isOpened():
        cap_a.release()
        cap_b.release()
        raise RuntimeError("Could not reopen videos for rendering.")

    start_a = max(0.0, offset)
    end_a = min(info_a["duration"], offset + info_b["duration"])

    if end_a <= start_a:
        cap_a.release()
        cap_b.release()
        raise RuntimeError("No overlapping interval for estimated offset.")

    output_fps = info_a["fps"]
    total_frames = int((end_a - start_a) * output_fps)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*OUTPUT_FOURCC),
        output_fps,
        (ANALYSIS_WIDTH * 2, ANALYSIS_HEIGHT),
    )
    if not writer.isOpened():
        cap_a.release()
        cap_b.release()
        raise RuntimeError(f"Cannot create output video: {output_path}")

    written = 0
    for output_index in range(total_frames):
        time_a = start_a + output_index / output_fps
        time_b = time_a - offset

        frame_index_a = int(round(time_a * info_a["fps"]))
        frame_index_b = int(round(time_b * info_b["fps"]))

        cap_a.set(cv2.CAP_PROP_POS_FRAMES, frame_index_a)
        cap_b.set(cv2.CAP_PROP_POS_FRAMES, frame_index_b)

        ok_a, frame_a = cap_a.read()
        ok_b, frame_b = cap_b.read()
        if not ok_a or not ok_b:
            break

        frame_a = cv2.resize(frame_a, (ANALYSIS_WIDTH, ANALYSIS_HEIGHT))
        frame_b = cv2.resize(frame_b, (ANALYSIS_WIDTH, ANALYSIS_HEIGHT))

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
# 9. PROCESS ONE CAMERA B CASE
# ============================================================

def process_case(path_a, path_b, info_a, case_number, match_writer):
    print("\\n" + "=" * 72)
    print(f"[{case_number}] {path_b.name}")
    print("=" * 72)

    info_b = get_video_info(path_b)

    print("Sampling Camera A and Camera B...")
    frames_a, times_a = sample_video(path_a, info_a["fps"])
    frames_b, times_b = sample_video(path_b, info_b["fps"])

    print(f"Sampled frames: A={len(frames_a)}, B={len(frames_b)}")

    print("Extracting visual activity features...")
    features_a = extract_transition_features(frames_a)
    features_b = extract_transition_features(frames_b)

    activity_a = build_activity_signal(features_a)
    activity_b = build_activity_signal(features_b)

    print("Detecting candidate visual events...")
    events_a = detect_events(activity_a)
    events_b = detect_events(activity_b)
    print(f"Candidate events: A={len(events_a)}, B={len(events_b)}")

    descriptors_a = describe_events(events_a, features_a, activity_a)
    descriptors_b = describe_events(events_b, features_b, activity_b)

    event_times_a = (
        times_a[events_a] if len(events_a) else np.empty(0)
    )
    event_times_b = (
        times_b[events_b] if len(events_b) else np.empty(0)
    )

    print("Matching event descriptors...")
    matches = match_events(
        descriptors_a,
        descriptors_b,
        event_times_a,
        event_times_b,
    )

    for time_a, time_b, distance in matches:
        match_writer.writerow({
            "case": path_b.name,
            "camera_a_event_time": f"{time_a:.4f}",
            "camera_b_event_time": f"{time_b:.4f}",
            "proposed_offset_seconds": f"{time_a - time_b:.4f}",
            "descriptor_distance": f"{distance:.6f}",
        })

    print(f"Candidate event matches: {len(matches)}")
    print("Estimating offset using RANSAC consensus...")
    estimate = estimate_offset_ransac(matches)

    if estimate is None:
        estimate = {
            "offset_seconds": 0.0,
            "matched_event_pairs": len(matches),
            "inlier_event_pairs": 0,
            "inlier_ratio": 0.0,
            "mean_descriptor_distance": 0.0,
            "confidence_heuristic": 0.0,
            "status": "LOW_CONFIDENCE",
        }

    output_path = OUTPUT_DIR / f"{path_b.stem}_event_matching_split.mp4"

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
        print(f"Estimated-offset render failed: {error}")
        print("Creating zero-offset diagnostic video instead.")
        written = render_split_video(
            path_a, path_b, info_a, info_b, 0.0, output_path
        )

    print(f"Estimated offset (B relative to A): {estimate['offset_seconds']:+.3f} s")
    print(f"Matched event pairs: {estimate['matched_event_pairs']}")
    print(f"RANSAC inliers: {estimate['inlier_event_pairs']}")
    print(f"Inlier ratio: {estimate['inlier_ratio']:.3f}")
    print(f"Mean descriptor distance: {estimate['mean_descriptor_distance']:.4f}")
    print(f"Confidence heuristic: {estimate['confidence_heuristic']:.4f}")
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
        "candidate_events_a": len(events_a),
        "candidate_events_b": len(events_b),
        "candidate_event_matches": len(matches),
        "estimated_offset_seconds": estimate["offset_seconds"],
        "ransac_inlier_event_pairs": estimate["inlier_event_pairs"],
        "inlier_ratio": estimate["inlier_ratio"],
        "mean_descriptor_distance": estimate["mean_descriptor_distance"],
        "confidence_heuristic": estimate["confidence_heuristic"],
        "status": estimate["status"],
        "output_video": str(output_path),
        "output_frames": written,
    }


# ============================================================
# 10. MAIN: PROCESS ALL EDGE-CASE VIDEOS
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
    print("IDENTIFIABLE VISUAL EVENT MATCHING SYNCHRONIZATION")
    print("=" * 72)
    print(f"Camera A: {CAMERA_A_PATH}")
    print(f"Camera B cases: {len(camera_b_videos)}")
    print(f"Camera A FPS: {info_a['fps']:.3f}")
    print(f"Sampling rate: {SAMPLE_FPS} Hz")
    print("Offset estimation: visual event matching + RANSAC; no PTS used.")
    print("Event labels are generic visual activity peaks, not semantic tennis labels.")

    results = []
    matches_csv_path = OUTPUT_DIR / "identifiable_event_matches.csv"

    with open(matches_csv_path, "w", newline="", encoding="utf-8") as match_file:
        match_writer = csv.DictWriter(
            match_file,
            fieldnames=[
                "case",
                "camera_a_event_time",
                "camera_b_event_time",
                "proposed_offset_seconds",
                "descriptor_distance",
            ],
        )
        match_writer.writeheader()

        for number, path_b in enumerate(camera_b_videos, start=1):
            try:
                results.append(
                    process_case(
                        CAMERA_A_PATH,
                        path_b,
                        info_a,
                        number,
                        match_writer,
                    )
                )
            except Exception as error:
                print(f"FAILED {path_b.name}: {error}")
                results.append({
                    "case": path_b.name,
                    "status": "FAILED",
                    "error": str(error),
                })

    results_csv_path = OUTPUT_DIR / "event_matching_results.csv"

    columns = [
        "case",
        "camera_a_fps",
        "camera_b_fps",
        "camera_a_frames",
        "camera_b_frames",
        "camera_a_duration_seconds",
        "camera_b_duration_seconds",
        "sample_fps",
        "candidate_events_a",
        "candidate_events_b",
        "candidate_event_matches",
        "estimated_offset_seconds",
        "ransac_inlier_event_pairs",
        "inlier_ratio",
        "mean_descriptor_distance",
        "confidence_heuristic",
        "status",
        "output_video",
        "output_frames",
        "error",
    ]

    with open(results_csv_path, "w", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    processed = sum(
        row.get("status") in ("ESTIMATED", "LOW_CONFIDENCE")
        for row in results
    )

    print("\\n" + "=" * 72)
    print("IDENTIFIABLE EVENT MATCHING COMPLETE")
    print("=" * 72)
    print(f"Videos found: {len(camera_b_videos)}")
    print(f"Processed: {processed}")
    print(f"Failed: {len(camera_b_videos) - processed}")
    print(f"Event match details: {matches_csv_path.resolve()}")
    print(f"Summary CSV: {results_csv_path.resolve()}")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
