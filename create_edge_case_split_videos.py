"""Render each Camera B edge case against Camera A ground truth.

For every output frame, show Camera A and Camera B side by side when the
manifest maps Camera B's frame to a Camera A source frame. When the Camera B
frame has no valid source-time match (a removed interval or recording end),
show the Camera A ground-truth frame alone.

Inputs: dataset.mp4, edge_case_videos/*.mp4, edge_case_videos/ground_truth.json
Output: results/edge_case_splits/*_split.mp4
"""

from pathlib import Path
import json

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
CAMERA_A = ROOT / "dataset.mp4"
CAMERA_B_DIR = ROOT / "edge_case_videos"
MANIFEST = CAMERA_B_DIR / "ground_truth.json"
OUTPUT_DIR = ROOT / "results" / "edge_case_splits"
EXPECTED_CASES = 22
OUTPUT_CODEC = "mp4v"


def _info(capture: cv2.VideoCapture, path: Path) -> tuple[float, int, int, int]:
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or count <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Could not read valid video metadata: {path}")
    return fps, count, width, height


def _source_indices(case: dict, frame_count: int) -> list[int | None]:
    """Rebuild each output B frame's source-A frame from the generator edits."""
    number = int(case["case"])
    p = case.get("parameters", {})

    if number in (1, 2):
        indices = list(range(int(p["removed_initial_frames"]),
                             int(p["removed_initial_frames"]) + frame_count))
    elif number == 3:
        rate = float(p["clock_rate_factor"])
        indices = [int(i * rate) for i in range(frame_count)]
    elif number == 4:
        skipped = set(p["skipped_source_indices"])
        repeated = set(p["repeated_source_indices"])
        indices = []
        for source_i in range(int(case["frame_count"]) + len(skipped)):
            if source_i in skipped:
                continue
            indices.append(source_i)
            if source_i in repeated:
                indices.append(source_i)
    elif number == 5:
        dropped = set(p["dropped_source_frame_indices"])
        indices = [i for i in range(frame_count + len(dropped)) if i not in dropped]
    elif number == 6:
        duplicates = set(p["duplicated_after_source_indices"])
        indices = []
        for i in range(frame_count):
            indices.append(i)
            if i in duplicates:
                indices.append(i)
    elif number == 7:
        indices = list(range(frame_count))
        for first, second in p["swapped_frame_pairs"]:
            indices[first], indices[second] = indices[second], indices[first]
    elif number == 8:
        missing = int(p["missing_source_frame_index"])
        indices = [i for i in range(frame_count + 1) if i != missing]
    elif number in (9, 13, 18, 19, 20):
        indices = list(range(frame_count))
    elif number == 10:
        indices = []
        events = {int(e["source_index"]): e["event"]
                  for e in p["timestamp_anomaly_events"]}
        for i in range(frame_count):
            indices.append(i)
            if events.get(i) == "duplicate":
                indices.append(i)
    elif number == 11:
        start = int(p["start_trim_frames"])
        indices = list(range(start, start + frame_count))
    elif number == 12:
        start = int(p["source_start_frame"])
        indices = list(range(start, start + frame_count))
    elif number in (14, 16):
        lo, hi = p.get("missing_source_interval", p.get("interruption_source_interval"))
        indices = list(range(lo)) + list(range(hi, hi + frame_count - lo))
    elif number == 15:
        lo, hi = p["repeated_source_interval"]
        indices = list(range(hi)) + list(range(lo, hi)) + list(range(hi, frame_count - (hi - lo)))
    elif number == 17:
        indices = list(range(frame_count))
    elif number == 21:
        indices = list(range(frame_count))
    elif number == 22:
        rate = 1.0 + float(p["drift_ppm"]) / 1_000_000.0
        source_count = int(frame_count / int(p["repeat_count"]))
        indices = [int(i * rate) % max(1, source_count)
                   for i in range(frame_count)]
    else:
        raise ValueError(f"No ground-truth frame mapping for case {number}")

    indices = indices[:frame_count]
    return [i if i is not None and i >= 0 else None for i in indices]


def create_ground_truth_video(camera_a_path: Path, camera_b_path: Path,
                              case: dict, output_path: Path) -> None:
    cap_a = cv2.VideoCapture(str(camera_a_path))
    cap_b = cv2.VideoCapture(str(camera_b_path))
    writer = None
    try:
        if not cap_a.isOpened() or not cap_b.isOpened():
            raise RuntimeError(f"Could not open input video for {camera_b_path.name}")
        fps_a, count_a, width_a, height_a = _info(cap_a, camera_a_path)
        fps_b, count_b, width_b, height_b = _info(cap_b, camera_b_path)
        mapping = _source_indices(case, count_b)
        if len(mapping) != count_b:
            raise RuntimeError(f"Ground-truth mapping length mismatch for {camera_b_path.name}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*OUTPUT_CODEC),
                                 fps_b, (width_a * 2, height_a))
        if not writer.isOpened():
            raise RuntimeError(f"Could not create output video: {output_path}")

        cache_index = -1
        frame_a = None
        for b_index, source_index in enumerate(mapping):
            ok_b, frame_b = cap_b.read()
            if not ok_b:
                break
            if source_index is not None and source_index < count_a:
                if source_index != cache_index:
                    if source_index == cache_index + 1:
                        ok_a, frame_a = cap_a.read()
                    else:
                        cap_a.set(cv2.CAP_PROP_POS_FRAMES, source_index)
                        ok_a, frame_a = cap_a.read()
                    cache_index = source_index if ok_a else -1
                if frame_a is not None:
                    left = cv2.resize(frame_a, (width_a, height_a))
                    right = cv2.resize(frame_b, (width_a, height_a))
                    canvas = np.hstack((left, right))
                    title = f"SYNCED | Camera A ground truth + Camera B | frame {b_index}"
                else:
                    canvas = cv2.resize(frame_b, (width_a * 2, height_a))
                    title = "NO GROUND-TRUTH MATCH | Camera B"
            elif source_index is not None:
                cap_a.set(cv2.CAP_PROP_POS_FRAMES, count_a - 1)
                ok_a, frame_a = cap_a.read()
                if not ok_a:
                    frame_a = np.zeros((height_a, width_a, 3), dtype=np.uint8)
                canvas = cv2.resize(frame_a, (width_a * 2, height_a))
                title = "NON-SYNCED | Camera A ground truth | recording ended"
            else:
                # Use the output-time position as Camera A's ground-truth time.
                gt_index = min(int(b_index * fps_a / fps_b), count_a - 1)
                if gt_index == cache_index + 1:
                    ok_a, frame_a = cap_a.read()
                else:
                    cap_a.set(cv2.CAP_PROP_POS_FRAMES, gt_index)
                    ok_a, frame_a = cap_a.read()
                cache_index = gt_index if ok_a else -1
                if not ok_a:
                    frame_a = np.zeros((height_a, width_a, 3), dtype=np.uint8)
                canvas = cv2.resize(frame_a, (width_a * 2, height_a))
                title = f"NON-SYNCED | Camera A ground truth | frame {gt_index}"

            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (0, 0, 0), -1)
            cv2.putText(canvas, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        cap_a.release()
        cap_b.release()
        if writer is not None:
            writer.release()
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Output video was not written correctly: {output_path}")


def main() -> None:
    if not CAMERA_A.is_file():
        raise FileNotFoundError(f"Camera A ground-truth video not found: {CAMERA_A}")
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Ground-truth manifest not found: {MANIFEST}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases = {item["file"]: item for item in manifest["cases"]}
    camera_b_videos = sorted(CAMERA_B_DIR.glob("*.mp4"))
    if len(camera_b_videos) != EXPECTED_CASES:
        raise RuntimeError(f"Expected {EXPECTED_CASES} Camera B videos, found {len(camera_b_videos)}")
    for number, path_b in enumerate(camera_b_videos, start=1):
        if path_b.name not in cases:
            raise RuntimeError(f"No ground-truth metadata for {path_b.name}")
        output = OUTPUT_DIR / f"{path_b.stem}_split.mp4"
        print(f"[{number}/{EXPECTED_CASES}] {path_b.name} -> {output.name}")
        create_ground_truth_video(CAMERA_A, path_b, cases[path_b.name], output)
    print(f"Done: {EXPECTED_CASES} ground-truth comparison videos saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
