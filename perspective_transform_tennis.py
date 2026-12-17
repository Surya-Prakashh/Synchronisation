"""
Simple perspective transformation for a tennis video.

Install:
    pip install opencv-python

Run:
    python perspective_transform_tennis.py

Keep this script in the same folder as dataset(1).mp4.
Edit INPUT_VIDEO / OUTPUT_VIDEO below if needed.

This applies a 2D four-point homography to every frame. It changes image
perspective, but cannot create a true opposite-side camera view or reveal
surfaces hidden from the original camera.
"""

import cv2
import numpy as np
import os

INPUT_VIDEO = "dataset.mp4"
OUTPUT_VIDEO = "tennis_perspective_transformed.mp4"

# Destination corners as fractions of output width and height.
# Order: top-left, top-right, bottom-left, bottom-right.
# This setting narrows the far/top part and widens the near/bottom part.
DESTINATION_POINTS = [
    (0.10, 0.00),  # top-left
    (0.90, 0.00),  # top-right
    (0.00, 1.00),  # bottom-left
    (1.00, 1.00),  # bottom-right
]

ZOOM = 1.0


def main():
    if not os.path.isfile(INPUT_VIDEO):
        raise FileNotFoundError(
            f"Video not found: {INPUT_VIDEO}. Put this script beside the video "
            "or edit INPUT_VIDEO at the top of this file."
        )

    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {INPUT_VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    src = np.float32([
        [0, 0],
        [width - 1, 0],
        [0, height - 1],
        [width - 1, height - 1],
    ])

    dst = np.float32([
        [DESTINATION_POINTS[0][0] * (width - 1),
         DESTINATION_POINTS[0][1] * (height - 1)],
        [DESTINATION_POINTS[1][0] * (width - 1),
         DESTINATION_POINTS[1][1] * (height - 1)],
        [DESTINATION_POINTS[2][0] * (width - 1),
         DESTINATION_POINTS[2][1] * (height - 1)],
        [DESTINATION_POINTS[3][0] * (width - 1),
         DESTINATION_POINTS[3][1] * (height - 1)],
    ])

    # Compute one homography and reuse it for every video frame.
    H = cv2.getPerspectiveTransform(src, dst)

    if ZOOM != 1.0:
        zoom_matrix = np.array([
            [ZOOM, 0, (1.0 - ZOOM) * width / 2.0],
            [0, ZOOM, (1.0 - ZOOM) * height / 2.0],
            [0, 0, 1],
        ], dtype=np.float32)
        H = zoom_matrix @ H

    output = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not output.isOpened():
        cap.release()
        raise RuntimeError("Could not create output MP4.")

    frame_index = 0
    print(f"Processing {total_frames} frames at {fps:.3f} FPS...")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        warped = cv2.warpPerspective(
            frame,
            H,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        output.write(warped)
        frame_index += 1

        if frame_index % 100 == 0:
            print(f"Processed {frame_index}/{total_frames}")

    cap.release()
    output.release()

    print("Done.")
    print("Saved:", os.path.abspath(OUTPUT_VIDEO))
    print("Frames written:", frame_index)


if __name__ == "__main__":
    main()
