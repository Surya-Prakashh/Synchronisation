"""
ALGORITHM 1: PTS ALIGNMENT
=========================
Compares per-frame presentation timestamps (PTS) from Camera A and each
Camera B edge-case video, then creates side-by-side MP4 outputs.

Expected folders:
project/
  dataset.mp4
  edge_case_videos/       # 22 Camera B test MP4s
  pts_alignment.py

Output:
  results/pts/
    <case_name>_pts_split.mp4
    pts_results.csv

Install:
  pip install opencv-python numpy

FFmpeg/FFprobe must be installed and available on PATH.

IMPORTANT:
PTS is a timestamp within a file, not necessarily the camera's real-world
clock. If both MP4s were independently written and reset to PTS=0, PTS alone
cannot discover their real start-time offset. This script reports that
limitation rather than inventing a synchronization result.
"""

from pathlib import Path
import csv
import json
import shutil
import subprocess

import cv2
import numpy as np


# --------------------------- CONFIGURATION ---------------------------

ROOT = Path(__file__).resolve().parent
CAMERA_A = ROOT / "dataset.mp4"
CAMERA_B_FOLDER = ROOT / "edge_case_videos"
OUTPUT_FOLDER = ROOT / "results" / "pts"

FFPROBE = "ffprobe"       # Use full path here if FFprobe is not on PATH.
OUTPUT_CODEC = "mp4v"
DEFAULT_FPS = 30.0
MATCH_TOLERANCE_SEC = 0.03  # About one frame at 30 FPS.


# --------------------------- CHECK INPUTS ---------------------------

def check_environment():
    """Check that FFprobe, Camera A, and the Camera B folder exist."""
    if shutil.which(FFPROBE) is None:
        raise RuntimeError(
            "ffprobe not found. Install FFmpeg, add its bin folder to PATH, "
            "and reopen PowerShell."
        )

    if not CAMERA_A.is_file():
        raise FileNotFoundError(f"Camera A not found: {CAMERA_A}")

    if not CAMERA_B_FOLDER.is_dir():
        raise FileNotFoundError(
            f"Camera B edge-case folder not found: {CAMERA_B_FOLDER}"
        )

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# --------------------------- EXTRACT PTS ---------------------------

def extract_pts(video_path):
    """
    Ask FFprobe for each frame's best_effort_timestamp_time.

    PTS is returned in seconds. None means FFprobe did not provide a
    timestamp for that decoded frame.
    """
    command = [
        FFPROBE,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time",
        "-of", "json",
        str(video_path)
    ]

    # Run FFprobe and stop with an error if the command fails.
    result = subprocess.run(
        command, capture_output=True, text=True, check=True
    )

    # Convert FFprobe's JSON output into Python data.
    data = json.loads(result.stdout)

    pts = []
    for frame_info in data.get("frames", []):
        value = frame_info.get("best_effort_timestamp_time")

        # Preserve missing timestamps as None.
        if value in (None, "", "N/A"):
            pts.append(None)
        else:
            pts.append(float(value))

    return pts


# --------------------------- DECODE VIDEO FRAMES ---------------------------

def read_frames(video_path):
    """
    Decode all image frames using OpenCV.

    Returns the frame list and the video's nominal FPS.
    The frame order corresponds to presentation/decode order for these
    ordinary MP4 test files.
    """
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = DEFAULT_FPS

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)

    cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")

    return frames, float(fps)


# --------------------------- VALIDATE PTS ---------------------------

def prepare_pts(raw_pts, frame_count):
    """
    Make a PTS array the same length as the decoded frame list.

    Missing timestamps are filled using the median positive timestamp
    interval. This is only a fallback for making a preview; it does not
    reconstruct the true missing timestamp.
    """
    valid = [x for x in raw_pts if x is not None]
    if len(valid) < 2:
        raise ValueError("Not enough valid frame timestamps.")

    # Estimate the normal time between frames.
    diffs = np.diff(np.asarray(valid, dtype=float))
    positive_diffs = diffs[diffs > 0]
    if len(positive_diffs) == 0:
        raise ValueError("PTS has no increasing timestamp intervals.")

    median_interval = float(np.median(positive_diffs))

    # Match timestamp list length to the number of decoded frames.
    values = list(raw_pts[:frame_count])
    while len(values) < frame_count:
        values.append(None)

    # Fill missing values by continuing from the previous timestamp.
    cleaned = []
    for value in values:
        if value is None:
            value = (
                cleaned[-1] + median_interval if cleaned
                else valid[0]
            )
        cleaned.append(float(value))

    # Check whether the original known PTS values were monotonic.
    known = [x for x in values if x is not None]
    monotonic = all(
        known[i] <= known[i + 1] for i in range(len(known) - 1)
    )

    return np.asarray(cleaned), {
        "missing_pts": sum(x is None for x in values),
        "monotonic": monotonic,
        "median_frame_interval_sec": median_interval
    }


# --------------------------- ESTIMATE PTS OFFSET ---------------------------

def estimate_pts_offset(pts_a, pts_b):
    """
    Calculate the difference between the first PTS values.

    Convention:
        offset = first PTS of B - first PTS of A

    A positive value means B's first timestamp is later, assuming both
    timestamp streams use the same clock/time origin.

    If both files were reset to zero independently, this returns zero;
    that does NOT prove that the physical cameras started together.
    """
    return float(pts_b[0] - pts_a[0])


# --------------------------- MATCH FRAMES BY PTS ---------------------------

def match_by_pts(pts_a, pts_b, offset):
    """
    For every Camera A PTS, find the nearest Camera B PTS.

    B is shifted onto A's assumed time axis by subtracting the estimated
    start offset. A match is accepted only within MATCH_TOLERANCE_SEC.

    Returns:
        matches: Camera B frame index, or None if no close match exists.
        errors: absolute PTS matching error in seconds, or None.
    """
    adjusted_b = pts_b - offset
    matches = []
    errors = []

    for time_a in pts_a:
        # Find the B timestamp with the smallest absolute time difference.
        distance = np.abs(adjusted_b - time_a)
        best_index = int(np.argmin(distance))
        best_error = float(distance[best_index])

        if best_error <= MATCH_TOLERANCE_SEC:
            matches.append(best_index)
            errors.append(best_error)
        else:
            matches.append(None)
            errors.append(None)

    return matches, errors


# --------------------------- MAKE SPLIT-SCREEN VIDEO ---------------------------

def make_split_video(output_path, frames_a, frames_b, matches, fps):
    """
    Write Camera A on the left and the PTS-matched Camera B frame on the right.

    If no timestamp match exists, the right panel is black and says
    NO PTS MATCH. This makes unmatched intervals visible to the reviewer.
    """
    height, width = frames_a[0].shape[:2]
    output_size = (width * 2, height)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*OUTPUT_CODEC),
        fps,
        output_size
    )

    if not writer.isOpened():
        raise RuntimeError(f"Could not create {output_path}")

    for frame_number, frame_a in enumerate(frames_a):
        # Normalize Camera A panel dimensions.
        left = cv2.resize(frame_a, (width, height))

        b_index = matches[frame_number]

        if b_index is None:
            # No close PTS match: display a black warning panel.
            right = np.zeros_like(left)
            cv2.putText(
                right, "NO PTS MATCH", (20, height // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2,
                cv2.LINE_AA
            )
        else:
            # Display the Camera B frame selected by PTS.
            right = cv2.resize(frames_b[b_index], (width, height))

        # Burn camera labels into the output for easy visual inspection.
        cv2.putText(
            left, "CAMERA A - REFERENCE", (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            cv2.LINE_AA
        )
        cv2.putText(
            right, "CAMERA B - PTS MATCH", (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
            cv2.LINE_AA
        )

        # Combine the two panels horizontally and write one output frame.
        writer.write(np.hstack((left, right)))

    writer.release()


# --------------------------- PROCESS ONE CASE ---------------------------

def process_case(frames_a, pts_a, fps_a, video_b_path):
    """
    Run PTS extraction, offset estimation, frame matching, and split-screen
    generation for one Camera B edge-case video.
    """
    print(f"Processing {video_b_path.name} ...")

    # Decode Camera B and extract its timestamps.
    frames_b, fps_b = read_frames(video_b_path)
    raw_pts_b = extract_pts(video_b_path)
    pts_b, info_b = prepare_pts(raw_pts_b, len(frames_b))

    # Estimate the PTS start offset and pair frames by timestamp.
    offset = estimate_pts_offset(pts_a, pts_b)
    matches, errors = match_by_pts(pts_a, pts_b, offset)

    # Calculate matching coverage and average timing error.
    matched = sum(index is not None for index in matches)
    unmatched = len(matches) - matched
    valid_errors = [x for x in errors if x is not None]
    mean_error_ms = (
        float(np.mean(valid_errors) * 1000) if valid_errors else None
    )
    coverage = matched / len(matches) * 100

    # Independently generated zero-based MP4s do not share a proven clock.
    both_start_at_zero = abs(pts_a[0]) < 1e-6 and abs(pts_b[0]) < 1e-6

    if both_start_at_zero:
        status = "CANNOT_PROVE_REAL_WORLD_OFFSET_FROM_PTS"
    elif not info_b["monotonic"]:
        status = "NON_MONOTONIC_PTS_REVIEW"
    else:
        status = "PTS_MATCH_CREATED_SHARED_TIMEBASE_ASSUMED"

    # Build output path from the input case filename.
    output_path = OUTPUT_FOLDER / f"{video_b_path.stem}_pts_split.mp4"

    # Generate the side-by-side synchronized preview.
    make_split_video(
        output_path, frames_a, frames_b, matches, fps_a
    )

    # Return a dictionary; the batch runner writes these to CSV.
    return {
        "case": video_b_path.name,
        "output": str(output_path),
        "camera_a_frame_count": len(frames_a),
        "camera_b_frame_count": len(frames_b),
        "camera_a_fps": fps_a,
        "camera_b_fps": fps_b,
        "camera_a_first_pts_sec": float(pts_a[0]),
        "camera_b_first_pts_sec": float(pts_b[0]),
        "pts_offset_estimate_ms": offset * 1000,
        "matched_frames": matched,
        "unmatched_frames": unmatched,
        "match_coverage_percent": coverage,
        "mean_pts_match_error_ms": mean_error_ms,
        "camera_b_pts_monotonic": info_b["monotonic"],
        "camera_b_missing_pts": info_b["missing_pts"],
        "status": status
    }


# --------------------------- SAVE CSV REPORT ---------------------------

def save_csv(rows):
    """Write one result row per Camera B case into pts_results.csv."""
    if not rows:
        print("No result rows to save.")
        return

    report_path = OUTPUT_FOLDER / "pts_results.csv"

    # Use all dictionary keys as the CSV column headers.
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV report: {report_path}")


# --------------------------- MAIN BATCH RUNNER ---------------------------

def main():
    """
    Load Camera A once, then run PTS alignment independently on every
    MP4 in edge_case_videos. A failure in one case does not stop the batch.
    """
    check_environment()

    # Find all Camera B test videos.
    case_files = sorted(CAMERA_B_FOLDER.glob("*.mp4"))
    if not case_files:
        raise RuntimeError(f"No Camera B MP4 files in {CAMERA_B_FOLDER}")

    print("Loading Camera A reference...")
    frames_a, fps_a = read_frames(CAMERA_A)

    # Extract and validate Camera A PTS once for all 22 comparisons.
    raw_pts_a = extract_pts(CAMERA_A)
    pts_a, info_a = prepare_pts(raw_pts_a, len(frames_a))

    print(f"Camera A frames: {len(frames_a)}")
    print(f"Camera A FPS: {fps_a:.3f}")
    print(f"Camera A PTS monotonic: {info_a['monotonic']}")
    print(f"Camera B cases found: {len(case_files)}")

    rows = []

    # Each iteration compares the same Camera A reference with one B case.
    for case_number, video_b_path in enumerate(case_files, start=1):
        try:
            row = process_case(frames_a, pts_a, fps_a, video_b_path)
            row["case_number"] = case_number
            rows.append(row)

            print(
                f"Offset={row['pts_offset_estimate_ms']:.3f} ms | "
                f"Coverage={row['match_coverage_percent']:.1f}% | "
                f"{row['status']}"
            )

        except Exception as error:
            # Record the failure and continue with the next edge case.
            print(f"FAILED {video_b_path.name}: {error}")
            rows.append({
                "case": video_b_path.name,
                "output": "",
                "status": f"FAILED: {error}"
            })

    # Save results for later algorithm comparison.
    save_csv(rows)

    # Count only the cases for which a split-screen file was produced.
    created = sum(bool(row.get("output")) for row in rows)

    print("\n========== PTS ALGORITHM FINISHED ==========")
    print(f"Cases discovered: {len(case_files)}")
    print(f"Split-screen videos created: {created}")
    print(f"Output directory: {OUTPUT_FOLDER.resolve()}")
    print("============================================")


# Execute main only when this file is run directly.
if __name__ == "__main__":
    main()
