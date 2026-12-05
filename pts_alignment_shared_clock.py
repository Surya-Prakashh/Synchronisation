"""
LVLUP PTS synchronization using a SHARED capture-time reference.

Install: pip install av opencv-python numpy
Required files beside this script:
  dataset.mp4
  edge_case_videos/*.mp4
  shared_timestamps.json

The manifest must contain the known Camera B start offset (seconds) relative
to Camera A for every case. Positive = B started later; negative = earlier.
These offsets must come from a common clock / trusted ground truth.

This script does NOT infer the offset from MP4 PTS. It combines:
  absolute frame time = known camera start time + frame PTS
"""

from pathlib import Path
import json, csv
from datetime import datetime, timezone
import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
A_PATH = ROOT / "dataset.mp4"
B_DIR = ROOT / "edge_case_videos"
MANIFEST = ROOT / "shared_timestamps.json"
OUT = ROOT / "results" / "pts_shared_clock"
OUT.mkdir(parents=True, exist_ok=True)

TOLERANCE_SEC = 0.040
FOURCC = "mp4v"


def parse_utc(value):
    """Parse an ISO-8601 timestamp with timezone, such as 2026-12-01T10:00:00Z."""
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Timestamp must include a timezone, preferably Z (UTC).")
    return dt.astimezone(timezone.utc).timestamp()


def read_manifest():
    """Read Camera A's UTC start and each Camera B case's known offset in seconds."""
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Create {MANIFEST.name} from the supplied template.")
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return parse_utc(data["camera_a_start_utc"]), data["camera_b_offset_seconds"]


def decode_with_pts(path):
    """
    Decode frames with PyAV and retain each frame's PTS in seconds.
    Returns BGR frames, PTS array and estimated FPS.
    """
    container = av.open(str(path))
    stream = container.streams.video[0]
    frames, pts = [], []

    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        pts.append(float(frame.pts * stream.time_base))
        frames.append(frame.to_ndarray(format="bgr24"))

    container.close()
    pts = np.asarray(pts, dtype=np.float64)

    if len(frames) < 2:
        raise ValueError(f"Not enough timestamped frames: {path.name}")
    if np.any(np.diff(pts) < 0):
        raise ValueError(f"Non-monotonic PTS: {path.name}")

    intervals = np.diff(pts)
    intervals = intervals[intervals > 0]
    fps = 1.0 / float(np.median(intervals)) if len(intervals) else 30.0
    return frames, pts, fps


def resize_height(frame, height):
    """Resize a frame to the requested height without changing its aspect ratio."""
    h, w = frame.shape[:2]
    return frame if h == height else cv2.resize(
        frame, (round(w * height / h), height)
    )


def label_frame(frame, label):
    """Add a black title strip identifying the camera and pair number."""
    result = frame.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(result, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def process_case(a_frames, a_pts, a_start_utc, b_path, b_offset_sec):
    """
    Synchronize one B case against A.

    Absolute frame time = camera's known UTC start + frame-relative PTS.
    Match each A frame in the common recording interval to its nearest B
    frame in absolute time. Only pairs within TOLERANCE_SEC are accepted.
    """
    b_frames, b_pts, _ = decode_with_pts(b_path)
    b_start_utc = a_start_utc + float(b_offset_sec)

    a_abs = a_start_utc + a_pts
    b_abs = b_start_utc + b_pts

    # Restrict matching to the period both cameras actually recorded.
    overlap_start = max(a_abs[0], b_abs[0])
    overlap_end = min(a_abs[-1], b_abs[-1])
    if overlap_end <= overlap_start:
        raise ValueError("No temporal overlap between the two recordings.")

    a_indices = np.flatnonzero((a_abs >= overlap_start) & (a_abs <= overlap_end))
    pairs, errors = [], []

    for ai in a_indices:
        # Find the B timestamp immediately before and after this A timestamp.
        pos = int(np.searchsorted(b_abs, a_abs[ai]))
        candidates = []
        if pos < len(b_abs):
            candidates.append(pos)
        if pos > 0:
            candidates.append(pos - 1)
        if not candidates:
            continue

        bi = min(candidates, key=lambda j: abs(b_abs[j] - a_abs[ai]))
        error = abs(b_abs[bi] - a_abs[ai])
        if error <= TOLERANCE_SEC:
            pairs.append((int(ai), int(bi)))
            errors.append(float(error))

    if not pairs:
        raise ValueError("No matching frames within tolerance; check manifest offsets.")

    # Output at Camera A's approximate frame rate.
    da = np.diff(a_pts)
    da = da[da > 0]
    fps = 1.0 / float(np.median(da)) if len(da) else 30.0

    height = max(a_frames[0].shape[0], b_frames[0].shape[0])
    first_a = resize_height(a_frames[pairs[0][0]], height)
    first_b = resize_height(b_frames[pairs[0][1]], height)
    width = first_a.shape[1] + first_b.shape[1]

    output = OUT / f"{b_path.stem}_pts_shared_clock.mp4"
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*FOURCC),
                             fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create {output}")

    for number, (ai, bi) in enumerate(pairs, 1):
        fa = label_frame(resize_height(a_frames[ai], height), f"CAMERA A | pair {number}")
        fb = label_frame(resize_height(b_frames[bi], height), f"CAMERA B | pair {number}")
        writer.write(np.hstack((fa, fb)))
    writer.release()

    return {
        "case": b_path.name,
        "known_b_start_offset_seconds": float(b_offset_sec),
        "a_frames_in_overlap": int(len(a_indices)),
        "matched_pairs": int(len(pairs)),
        "coverage_percent": 100.0 * len(pairs) / max(1, len(a_indices)),
        "mean_timestamp_error_ms": 1000.0 * float(np.mean(errors)),
        "max_timestamp_error_ms": 1000.0 * float(np.max(errors)),
        "output_video": str(output),
        "status": "SYNCHRONIZED_USING_SHARED_CAPTURE_TIMESTAMPS"
    }


def main():
    """Process every Camera B MP4 independently against the Camera A reference."""
    if not A_PATH.exists():
        raise FileNotFoundError(f"Camera A video not found: {A_PATH}")
    if not B_DIR.exists():
        raise FileNotFoundError(f"Camera B folder not found: {B_DIR}")

    a_start, offsets = read_manifest()
    print("Loading Camera A...")
    a_frames, a_pts, a_fps = decode_with_pts(A_PATH)
    print(f"Camera A frames: {len(a_frames)} | estimated FPS: {a_fps:.3f}")

    cases = sorted(B_DIR.glob("*.mp4"))
    print(f"Camera B cases found: {len(cases)}")
    rows, skipped = [], []

    for path in cases:
        print(f"Processing {path.name} ...")
        if path.name not in offsets or offsets[path.name] is None:
            print("SKIPPED: Add this case's known shared-clock offset to the manifest.")
            skipped.append({"case": path.name, "reason": "Missing manifest offset"})
            continue

        try:
            row = process_case(a_frames, a_pts, a_start, path, offsets[path.name])
            rows.append(row)
            print(
                f"Known offset={float(offsets[path.name]) * 1000:.3f} ms | "
                f"Coverage={row['coverage_percent']:.1f}% | "
                f"Mean timestamp error={row['mean_timestamp_error_ms']:.2f} ms"
            )
            print(f"Output: {row['output_video']}")
        except Exception as exc:
            rows.append({"case": path.name, "status": "FAILED", "error": str(exc)})
            print(f"FAILED: {exc}")

    columns = [
        "case", "known_b_start_offset_seconds", "a_frames_in_overlap",
        "matched_pairs", "coverage_percent", "mean_timestamp_error_ms",
        "max_timestamp_error_ms", "output_video", "status", "error"
    ]
    with open(OUT / "pts_shared_clock_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    (OUT / "skipped_cases.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")
    success = sum(r.get("status") == "SYNCHRONIZED_USING_SHARED_CAPTURE_TIMESTAMPS" for r in rows)
    print("\\n========== PTS SHARED-CLOCK RUN FINISHED ==========")
    print(f"Cases discovered: {len(cases)}")
    print(f"Successfully synchronized: {success}")
    print(f"Skipped (missing timestamp data): {len(skipped)}")
    print(f"Results: {OUT / 'pts_shared_clock_results.csv'}")
    print(f"Videos: {OUT}")


if __name__ == "__main__":
    main()
