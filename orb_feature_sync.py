"""
ORB FEATURE-MATCHING VISUAL SYNCHRONIZATION
===========================================

Purpose
-------
Estimate the temporal offset between the original Camera A video and each
Camera B edge-case video using ORB visual features.

This script does NOT use MP4 PTS values or camera capture timestamps to
estimate the offset. It uses:
    1. Video FPS to convert sampled frame positions into seconds.
    2. ORB keypoints and binary descriptors from the decoded image pixels.
    3. Hamming-distance descriptor matching.
    4. RANSAC geometric consistency to score frame-pair matches.
    5. Temporal-lag scoring to find the strongest matching sequence.

Expected folder layout
---------------------
Synchronisation/
    dataset.mp4
    edge_case_videos/
        01_fixed_timing_offset.mp4
        ...
        22_long_duration_test.mp4
    orb_feature_sync.py

Install
-------
    pip install opencv-python numpy

Run
---
    python orb_feature_sync.py

Outputs
-------
results/orb/
    <case_name>_orb_split.mp4
    orb_results.csv

Important limitations
---------------------
- ORB works best when the two cameras see overlapping visual content.
- Large viewpoint changes, blur, darkness, moving players, and repeated court
  patterns can make feature matching ambiguous.
- This initial implementation estimates ONE global constant offset.
- The 5 Hz analysis sampling rate gives approximately 0.2-second lag steps.
  Increase SAMPLE_FPS for finer resolution, at the cost of more processing.
- A low-confidence result is still rendered for visual inspection.
"""

# SHARED OFFSET CONVENTION:
# offset_seconds = Camera B start time - Camera A start time.
# Positive => Camera B started later; align with time_B = time_A - offset.


import csv
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

CAMERA_A_PATH = Path("dataset.mp4")
CAMERA_B_DIR = Path("edge_case_videos")
OUTPUT_DIR = Path("results") / "orb"

# Analyse five frames per second initially.
# This gives 0.2-second lag resolution.
SAMPLE_FPS = 5.0

# Resize frames before feature extraction to reduce computation.
ANALYSIS_WIDTH = 320
ANALYSIS_HEIGHT = 180

# ORB feature detector configuration.
ORB_FEATURES = 700
ORB_SCALE_FACTOR = 1.2
ORB_PYRAMID_LEVELS = 8
ORB_EDGE_THRESHOLD = 15
ORB_FAST_THRESHOLD = 12

# Lowe ratio test: retain a match only when the best descriptor match
# is sufficiently better than the second-best match.
LOWE_RATIO = 0.75

# Minimum feature matches and RANSAC inliers for a usable frame-pair score.
MIN_GOOD_MATCHES = 8
MIN_RANSAC_INLIERS = 6

# Search temporal offsets from -120 seconds to +120 seconds.
MAX_OFFSET_SECONDS = 120.0

# Require at least this much shared timeline when evaluating a lag.
MIN_OVERLAP_SECONDS = 2.0

# A score below this threshold is reported as low confidence.
# This is a starting threshold, not a universal ORB confidence standard.
MIN_CONFIDENCE = 0.015

# Exclude the upper part of each frame, where synthetic case labels may
# be burned into the video. Set to 0.0 to disable cropping.
CROP_TOP_FRACTION = 0.12

# If Camera B is a horizontally flipped copy, flipping it back can make
# ORB descriptors more comparable. Both orientations are tested and the
# stronger frame-pair score is retained.
TEST_BOTH_HORIZONTAL_ORIENTATIONS = True

# Output video codec.
OUTPUT_FOURCC = "mp4v"

# Output video dimensions: two analysis-sized frames side by side.
OUTPUT_WIDTH = ANALYSIS_WIDTH * 2
OUTPUT_HEIGHT = ANALYSIS_HEIGHT


# ============================================================
# 2. VIDEO INFORMATION AND FRAME DECODING
# ============================================================

def get_video_info(video_path):
    """Read FPS, frame count, width and height using OpenCV metadata."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if not fps or fps <= 0:
        raise RuntimeError(f"Invalid FPS reported for: {video_path}")

    duration = frame_count / fps if frame_count > 0 else 0.0
    return {
        "fps": float(fps),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration": duration,
    }


def prepare_frame(frame):
    """Crop synthetic title area, resize, and convert to grayscale."""
    height, width = frame.shape[:2]

    crop_y = int(height * CROP_TOP_FRACTION)
    if crop_y < height - 10:
        frame = frame[crop_y:, :]

    frame = cv2.resize(
        frame,
        (ANALYSIS_WIDTH, ANALYSIS_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return gray


def extract_sampled_frames(video_path, video_fps):
    """
    Decode a video and retain frames at approximately SAMPLE_FPS.

    Each retained frame is stored with its local video time in seconds.
    These times are calculated from decoded frame position and FPS;
    MP4 PTS/camera timestamps are not read.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    sample_interval = 1.0 / SAMPLE_FPS
    next_sample_time = 0.0
    frame_index = 0

    sampled_frames = []
    sampled_times = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        local_time = frame_index / video_fps

        if local_time + 1e-9 >= next_sample_time:
            sampled_frames.append(prepare_frame(frame))
            sampled_times.append(local_time)
            next_sample_time += sample_interval

        frame_index += 1

    cap.release()

    return sampled_frames, np.asarray(sampled_times, dtype=np.float64)


# ============================================================
# 3. ORB KEYPOINT AND DESCRIPTOR EXTRACTION
# ============================================================

def create_orb():
    """Create a configured ORB detector/descriptor extractor."""
    return cv2.ORB_create(
        nfeatures=ORB_FEATURES,
        scaleFactor=ORB_SCALE_FACTOR,
        nlevels=ORB_PYRAMID_LEVELS,
        edgeThreshold=ORB_EDGE_THRESHOLD,
        fastThreshold=ORB_FAST_THRESHOLD,
    )


def extract_orb_features(frames, orb):
    """
    Extract keypoints and binary descriptors from every sampled frame.

    ORB:
      - Detects distinctive image locations (keypoints).
      - Computes a binary descriptor around each keypoint.
    """
    feature_sets = []

    for frame in frames:
        keypoints, descriptors = orb.detectAndCompute(frame, None)
        feature_sets.append((keypoints or [], descriptors))

    return feature_sets


# ============================================================
# 4. MATCH TWO FRAMES AND SCORE THEIR VISUAL SIMILARITY
# ============================================================

def match_frame_features(features_a, features_b, matcher):
    """
    Match ORB descriptors from one Camera A frame and one Camera B frame.

    Steps:
      1. KNN Hamming matching (two nearest matches).
      2. Lowe ratio filtering to reject ambiguous matches.
      3. RANSAC homography estimation to retain geometrically consistent
         matches.
      4. Return a normalized inlier score.

    The score is higher when a larger proportion of the detected features
    participate in a geometrically consistent match.
    """
    keypoints_a, descriptors_a = features_a
    keypoints_b, descriptors_b = features_b

    if descriptors_a is None or descriptors_b is None:
        return 0.0, 0, 0

    if len(keypoints_a) < MIN_GOOD_MATCHES:
        return 0.0, 0, 0

    if len(keypoints_b) < MIN_GOOD_MATCHES:
        return 0.0, 0, 0

    try:
        knn_matches = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    except cv2.error:
        return 0.0, 0, 0

    good_matches = []
    for pair in knn_matches:
        if len(pair) < 2:
            continue
        best, second = pair
        if best.distance < LOWE_RATIO * second.distance:
            good_matches.append(best)

    if len(good_matches) < MIN_GOOD_MATCHES:
        return 0.0, len(good_matches), 0

    points_a = np.float32(
        [keypoints_a[m.queryIdx].pt for m in good_matches]
    ).reshape(-1, 1, 2)

    points_b = np.float32(
        [keypoints_b[m.trainIdx].pt for m in good_matches]
    ).reshape(-1, 1, 2)

    try:
        _, inlier_mask = cv2.findHomography(
            points_a,
            points_b,
            cv2.RANSAC,
            4.0,
        )
    except cv2.error:
        return 0.0, len(good_matches), 0

    if inlier_mask is None:
        return 0.0, len(good_matches), 0

    inlier_count = int(inlier_mask.ravel().sum())
    if inlier_count < MIN_RANSAC_INLIERS:
        return 0.0, len(good_matches), inlier_count

    # Normalize the number of RANSAC inliers by the geometric mean of
    # the two frames' detected keypoint counts.
    denominator = np.sqrt(
        max(1, len(keypoints_a)) * max(1, len(keypoints_b))
    )
    score = float(inlier_count / denominator)

    return score, len(good_matches), inlier_count


# ============================================================
# 5. BUILD THE TEMPORAL FRAME-PAIR SIMILARITY MATRIX
# ============================================================

def build_similarity_matrix(features_a, features_b):
    """
    Compare sampled frames across both videos.

    matrix[i, j] represents the ORB visual-match score between:
        Camera A sampled frame i
        Camera B sampled frame j

    The strongest temporal alignment should form a high-scoring diagonal
    through this matrix.
    """
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    count_a = len(features_a)
    count_b = len(features_b)

    similarity = np.zeros((count_a, count_b), dtype=np.float32)

    # Also precompute descriptors for horizontally flipped Camera B frames
    # when requested. This supports the synthetic mirrored-camera videos.
    flipped_features_b = None

    if TEST_BOTH_HORIZONTAL_ORIENTATIONS:
        orb = create_orb()
        flipped_features_b = []
        for _, descriptors_frame in []:
            pass

        # The original grayscale frames are not retained here, so the
        # flipped feature sets are generated by the caller and supplied
        # through the optional global cache below.
        flipped_features_b = GLOBAL_FLIPPED_FEATURES

    for i in range(count_a):
        for j in range(count_b):
            score, _, _ = match_frame_features(
                features_a[i], features_b[j], matcher
            )

            if flipped_features_b is not None:
                flipped_score, _, _ = match_frame_features(
                    features_a[i], flipped_features_b[j], matcher
                )
                score = max(score, flipped_score)

            similarity[i, j] = score

    return similarity


# This cache is populated per case immediately before matrix construction.
GLOBAL_FLIPPED_FEATURES = None


def extract_flipped_b_features(frames_b):
    """Extract ORB features from horizontally flipped Camera B frames."""
    orb = create_orb()
    flipped_frames = [cv2.flip(frame, 1) for frame in frames_b]
    return extract_orb_features(flipped_frames, orb)


# ============================================================
# 6. TEMPORAL LAG SEARCH
# ============================================================

def estimate_offset_from_matrix(similarity, times_a, times_b):
    """
    Search diagonal bands of the similarity matrix.

    For a candidate offset:
        offset = Camera B start time - Camera A start time
        matching local times satisfy time_B = time_A - offset.

    Positive offset means Camera B started later than Camera A.
    For each candidate offset, collect frame-pair scores whose time
    difference is close to that offset and calculate their mean.

    This evaluates a sequence of matches rather than relying on one
    accidentally similar frame pair.
    """
    if len(times_a) < 2 or len(times_b) < 2:
        return None

    step = 1.0 / SAMPLE_FPS
    max_lag_steps = int(round(MAX_OFFSET_SECONDS * SAMPLE_FPS))
    min_pairs = max(3, int(round(MIN_OVERLAP_SECONDS * SAMPLE_FPS)))

    lag_results = []

    for lag_steps in range(-max_lag_steps, max_lag_steps + 1):
        lag_seconds = lag_steps * step

        # Pair sampled frames whose local-time difference is closest
        # to time_B = time_A - offset.
        scores = []
        for i, time_a in enumerate(times_a):
            target_time_b = time_a - lag_seconds
            j = int(np.argmin(np.abs(times_b - target_time_b)))

            if abs(times_b[j] - target_time_b) <= step * 0.55:
                scores.append(float(similarity[i, j]))

        if len(scores) < min_pairs:
            continue

        # Use a trimmed mean to reduce the effect of isolated false matches.
        scores = np.asarray(scores, dtype=np.float32)
        scores.sort()

        trim = int(len(scores) * 0.10)
        if trim > 0 and len(scores) - 2 * trim >= min_pairs:
            scores = scores[trim:-trim]

        lag_score = float(np.mean(scores))
        lag_results.append((lag_score, lag_seconds, len(scores)))

    if not lag_results:
        return None

    lag_results.sort(key=lambda item: item[0], reverse=True)

    best_score, best_offset, best_count = lag_results[0]

    # Find a second-best peak sufficiently far away from the winning lag.
    # Adjacent lag values often belong to the same broad peak.
    alternatives = [
        item[0]
        for item in lag_results[1:]
        if abs(item[1] - best_offset) >= 0.5
    ]
    second_score = max(alternatives) if alternatives else 0.0

    # Confidence combines absolute match strength and separation from
    # the next distinct temporal peak. It is a heuristic, not a probability.
    peak_separation = max(0.0, best_score - second_score)
    confidence = float(best_score * (1.0 + peak_separation))

    status = "ESTIMATED"
    if best_score < MIN_CONFIDENCE:
        status = "LOW_CONFIDENCE"

    return {
        "offset_seconds": float(best_offset),
        "best_score": float(best_score),
        "second_peak_score": float(second_score),
        "confidence": confidence,
        "matched_sample_pairs": int(best_count),
        "status": status,
    }


# ============================================================
# 7. GENERATE A SIDE-BY-SIDE VIDEO USING THE ESTIMATED OFFSET
# ============================================================

def make_split_screen_video(
    camera_a_path,
    camera_b_path,
    fps_a,
    fps_b,
    duration_a,
    duration_b,
    offset_seconds,
    output_path,
):
    """
    Create a side-by-side output using the estimated global offset.

    If offset is positive, Camera B started later:
        B local time = A local time - offset

    Video frames are selected using each video's FPS and local frame index.
    """
    cap_a = cv2.VideoCapture(str(camera_a_path))
    cap_b = cv2.VideoCapture(str(camera_b_path))

    if not cap_a.isOpened() or not cap_b.isOpened():
        cap_a.release()
        cap_b.release()
        raise RuntimeError("Could not reopen videos for output rendering.")

    # A-time interval during which both videos have corresponding content.
    start_a = max(0.0, offset_seconds)
    end_a = min(duration_a, offset_seconds + duration_b)

    if end_a <= start_a:
        cap_a.release()
        cap_b.release()
        raise RuntimeError("Estimated offset produced no overlapping interval.")

    output_fps = fps_a
    output_frames = int(np.floor((end_a - start_a) * output_fps))

    fourcc = cv2.VideoWriter_fourcc(*OUTPUT_FOURCC)
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        output_fps,
        (OUTPUT_WIDTH, OUTPUT_HEIGHT),
    )

    if not writer.isOpened():
        cap_a.release()
        cap_b.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    written = 0

    for output_index in range(output_frames):
        time_a = start_a + output_index / output_fps
        time_b = time_a - offset_seconds

        frame_index_a = int(round(time_a * fps_a))
        frame_index_b = int(round(time_b * fps_b))

        cap_a.set(cv2.CAP_PROP_POS_FRAMES, frame_index_a)
        cap_b.set(cv2.CAP_PROP_POS_FRAMES, frame_index_b)

        ok_a, frame_a = cap_a.read()
        ok_b, frame_b = cap_b.read()

        if not ok_a or not ok_b:
            break

        gray_a = prepare_frame(frame_a)
        gray_b = prepare_frame(frame_b)

        view_a = cv2.cvtColor(gray_a, cv2.COLOR_GRAY2BGR)
        view_b = cv2.cvtColor(gray_b, cv2.COLOR_GRAY2BGR)

        cv2.putText(
            view_a, "CAMERA A", (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
        )
        cv2.putText(
            view_b, "CAMERA B", (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2
        )

        combined = np.hstack((view_a, view_b))
        writer.write(combined)
        written += 1

    writer.release()
    cap_a.release()
    cap_b.release()

    return written


# ============================================================
# 8. PROCESS ONE CAMERA B EDGE-CASE VIDEO
# ============================================================

def process_one_case(camera_a_path, camera_b_path, camera_a_info, case_index):
    global GLOBAL_FLIPPED_FEATURES

    print("\n" + "=" * 72)
    print(f"[{case_index}] Processing: {camera_b_path.name}")
    print("=" * 72)

    # Decode and sample both videos.
    frames_a, times_a = extract_sampled_frames(
        camera_a_path, camera_a_info["fps"]
    )

    camera_b_info = get_video_info(camera_b_path)
    frames_b, times_b = extract_sampled_frames(
        camera_b_path, camera_b_info["fps"]
    )

    print(f"Camera A sampled frames: {len(frames_a)}")
    print(f"Camera B sampled frames: {len(frames_b)}")

    if len(frames_a) < 3 or len(frames_b) < 3:
        raise RuntimeError("Not enough sampled frames for ORB analysis.")

    # Extract ORB features from every sampled frame.
    orb = create_orb()
    print("Extracting ORB keypoints and descriptors...")

    features_a = extract_orb_features(frames_a, orb)
    features_b = extract_orb_features(frames_b, orb)

    # Optional mirrored-orientation feature extraction for Camera B.
    GLOBAL_FLIPPED_FEATURES = None
    if TEST_BOTH_HORIZONTAL_ORIENTATIONS:
        print("Extracting ORB features from flipped Camera B frames...")
        GLOBAL_FLIPPED_FEATURES = extract_flipped_b_features(frames_b)

    # Compare sampled frame pairs.
    print("Building ORB frame-pair similarity matrix...")
    similarity = build_similarity_matrix(features_a, features_b)

    # Search for the strongest temporal alignment.
    print("Searching for the best temporal lag...")
    estimate = estimate_offset_from_matrix(similarity, times_a, times_b)

    if estimate is None:
        estimate = {
            "offset_seconds": 0.0,
            "best_score": 0.0,
            "second_peak_score": 0.0,
            "confidence": 0.0,
            "matched_sample_pairs": 0,
            "status": "FAILED",
        }

    output_name = (
        f"{camera_b_path.stem}_orb_split.mp4"
    )
    output_path = OUTPUT_DIR / output_name

    # Always attempt to create an output video. If the estimate yields no
    # overlap, use zero offset as a visual diagnostic fallback.
    render_offset = estimate["offset_seconds"]

    try:
        written_frames = make_split_screen_video(
            camera_a_path,
            camera_b_path,
            camera_a_info["fps"],
            camera_b_info["fps"],
            camera_a_info["duration"],
            camera_b_info["duration"],
            render_offset,
            output_path,
        )
    except Exception as exc:
        print(f"Warning: rendering with estimated offset failed: {exc}")
        print("Trying zero-offset diagnostic rendering...")
        render_offset = 0.0
        written_frames = make_split_screen_video(
            camera_a_path,
            camera_b_path,
            camera_a_info["fps"],
            camera_b_info["fps"],
            camera_a_info["duration"],
            camera_b_info["duration"],
            render_offset,
            output_path,
        )

    print(f"Estimated offset (B relative to A): {estimate['offset_seconds']:+.3f} s")
    print(f"Best ORB score: {estimate['best_score']:.5f}")
    print(f"Second peak score: {estimate['second_peak_score']:.5f}")
    print(f"Confidence heuristic: {estimate['confidence']:.5f}")
    print(f"Status: {estimate['status']}")
    print(f"Output frames written: {written_frames}")
    print(f"Saved: {output_path}")

    return {
        "case": camera_b_path.name,
        "camera_a_fps": camera_a_info["fps"],
        "camera_b_fps": camera_b_info["fps"],
        "camera_a_frames": camera_a_info["frame_count"],
        "camera_b_frames": camera_b_info["frame_count"],
        "camera_a_duration_seconds": camera_a_info["duration"],
        "camera_b_duration_seconds": camera_b_info["duration"],
        "sample_fps": SAMPLE_FPS,
        "sampled_frames_a": len(frames_a),
        "sampled_frames_b": len(frames_b),
        "estimated_offset_seconds": estimate["offset_seconds"],
        "best_orb_score": estimate["best_score"],
        "second_peak_score": estimate["second_peak_score"],
        "confidence_heuristic": estimate["confidence"],
        "matched_sample_pairs": estimate["matched_sample_pairs"],
        "status": estimate["status"],
        "output_video": str(output_path),
        "output_frames": written_frames,
    }


# ============================================================
# 9. MAIN: PROCESS ALL 22 EDGE CASES
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CAMERA_A_PATH.exists():
        raise FileNotFoundError(
            f"Camera A video not found: {CAMERA_A_PATH.resolve()}"
        )

    if not CAMERA_B_DIR.exists():
        raise FileNotFoundError(
            f"Camera B folder not found: {CAMERA_B_DIR.resolve()}"
        )

    camera_b_videos = sorted(CAMERA_B_DIR.glob("*.mp4"))

    if not camera_b_videos:
        raise FileNotFoundError(
            f"No MP4 files found in: {CAMERA_B_DIR.resolve()}"
        )

    print("=" * 72)
    print("ORB FEATURE-MATCHING VISUAL SYNCHRONIZATION")
    print("=" * 72)
    print(f"Camera A: {CAMERA_A_PATH}")
    print(f"Camera B cases found: {len(camera_b_videos)}")
    print(f"Analysis sampling rate: {SAMPLE_FPS} Hz")
    print(f"Maximum offset search: +/- {MAX_OFFSET_SECONDS} seconds")
    print("Offset source: visual ORB matching (not camera timestamps)")

    camera_a_info = get_video_info(CAMERA_A_PATH)
    print(
        f"Camera A: {camera_a_info['frame_count']} frames, "
        f"{camera_a_info['fps']:.3f} FPS, "
        f"{camera_a_info['duration']:.2f} seconds"
    )

    results = []

    for index, camera_b_path in enumerate(camera_b_videos, start=1):
        try:
            result = process_one_case(
                CAMERA_A_PATH,
                camera_b_path,
                camera_a_info,
                index,
            )
            results.append(result)
        except Exception as exc:
            print(f"ERROR processing {camera_b_path.name}: {exc}")
            results.append({
                "case": camera_b_path.name,
                "status": "FAILED",
                "error": str(exc),
            })

    # Save one CSV containing every case.
    csv_path = OUTPUT_DIR / "orb_results.csv"

    all_columns = [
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
        "best_orb_score",
        "second_peak_score",
        "confidence_heuristic",
        "matched_sample_pairs",
        "status",
        "output_video",
        "output_frames",
        "error",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=all_columns)
        writer.writeheader()
        for result in results:
            writer.writerow(result)

    successful = sum(
        1 for result in results
        if result.get("status") in ("ESTIMATED", "LOW_CONFIDENCE")
    )

    print("\n" + "=" * 72)
    print("ORB SYNCHRONIZATION COMPLETE")
    print("=" * 72)
    print(f"Cases discovered: {len(camera_b_videos)}")
    print(f"Cases processed: {successful}")
    print(f"Cases failed: {len(camera_b_videos) - successful}")
    print(f"CSV report: {csv_path.resolve()}")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
