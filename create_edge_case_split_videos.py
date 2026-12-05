"""
Create side-by-side videos pairing the original Camera A clip with each
Camera B edge-case clip.

Inputs:
    dataset.mp4
    edge_case_videos/*.mp4

Output:
    results/edge_case_splits/*_split.mp4

Run:
    python create_edge_case_split_videos.py
"""

from pathlib import Path
import math

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
CAMERA_A = ROOT / "dataset.mp4"
CAMERA_B_DIR = ROOT / "edge_case_videos"
OUTPUT_DIR = ROOT / "results" / "edge_case_splits"
EXPECTED_CASES = 22
OUTPUT_CODEC = "mp4v"


def _video_info(capture: cv2.VideoCapture, path: Path) -> tuple[float, int, int, int]:
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Could not read valid video metadata: {path}")
    return fps, frame_count, width, height


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(
        frame,
        text,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return frame


def create_split_video(camera_a_path: Path, camera_b_path: Path, output_path: Path) -> None:
    cap_a = cv2.VideoCapture(str(camera_a_path))
    cap_b = cv2.VideoCapture(str(camera_b_path))
    writer = None

    try:
        if not cap_a.isOpened():
            raise RuntimeError(f"Could not open Camera A video: {camera_a_path}")
        if not cap_b.isOpened():
            raise RuntimeError(f"Could not open Camera B video: {camera_b_path}")

        fps_a, count_a, width_a, height_a = _video_info(cap_a, camera_a_path)
        fps_b, count_b, width_b, height_b = _video_info(cap_b, camera_b_path)
        output_frames = math.ceil(max(count_a / fps_a, count_b / fps_b) * fps_a)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*OUTPUT_CODEC),
            fps_a,
            (width_a * 2, height_a),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create output video: {output_path}")

        ok_a, frame_a = cap_a.read()
        ok_b, frame_b = cap_b.read()
        index_a = 0
        index_b = 0

        for output_index in range(output_frames):
            time_seconds = output_index / fps_a
            target_a = int(time_seconds * fps_a)
            target_b = int(time_seconds * fps_b)

            while ok_a and index_a < target_a:
                ok_a, next_frame = cap_a.read()
                if ok_a:
                    frame_a = next_frame
                    index_a += 1
            while ok_b and index_b < target_b:
                ok_b, next_frame = cap_b.read()
                if ok_b:
                    frame_b = next_frame
                    index_b += 1

            if time_seconds >= count_a / fps_a or not ok_a:
                panel_a = np.zeros((height_a, width_a, 3), dtype=np.uint8)
            else:
                panel_a = frame_a.copy()

            if time_seconds >= count_b / fps_b or not ok_b:
                panel_b = np.zeros((height_a, width_a, 3), dtype=np.uint8)
            else:
                panel_b = cv2.resize(frame_b, (width_a, height_a))

            panel_a = _label(panel_a, "Camera A (original)")
            panel_b = _label(panel_b, f"Camera B - {camera_b_path.stem}")
            writer.write(np.hstack((panel_a, panel_b)))
    finally:
        cap_a.release()
        cap_b.release()
        if writer is not None:
            writer.release()

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Output video was not written correctly: {output_path}")


def main() -> None:
    if not CAMERA_A.is_file():
        raise FileNotFoundError(f"Camera A video not found: {CAMERA_A}")
    if not CAMERA_B_DIR.is_dir():
        raise FileNotFoundError(f"Camera B folder not found: {CAMERA_B_DIR}")

    camera_b_videos = sorted(CAMERA_B_DIR.glob("*.mp4"))
    if len(camera_b_videos) != EXPECTED_CASES:
        raise RuntimeError(
            f"Expected {EXPECTED_CASES} Camera B videos in {CAMERA_B_DIR}, "
            f"found {len(camera_b_videos)}."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for number, camera_b_path in enumerate(camera_b_videos, start=1):
        output_path = OUTPUT_DIR / f"{camera_b_path.stem}_split.mp4"
        print(f"[{number}/{EXPECTED_CASES}] {camera_b_path.name} -> {output_path.name}")
        create_split_video(CAMERA_A, camera_b_path, output_path)

    output_videos = list(OUTPUT_DIR.glob("*_split.mp4"))
    if len(output_videos) != EXPECTED_CASES:
        raise RuntimeError(
            f"Expected {EXPECTED_CASES} split videos in {OUTPUT_DIR}, "
            f"found {len(output_videos)}."
        )
    print(f"Done: {len(output_videos)} split videos saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
