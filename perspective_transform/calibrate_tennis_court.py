"""
Interactive tennis-court calibration from one fixed-camera video.

Run outside Blender:
    pip install opencv-python numpy
    python calibrate_tennis_court.py

The script opens a video frame. Click these 8 court landmarks in order:
  1 near baseline LEFT corner
  2 near baseline RIGHT corner
  3 far baseline LEFT corner
  4 far baseline RIGHT corner
  5 near service line LEFT intersection with singles sideline
  6 near service line RIGHT intersection with singles sideline
  7 far service line LEFT intersection with singles sideline
  8 far service line RIGHT intersection with singles sideline

Court coordinates use metres:
  x = across court, y = along court, z = height.
  Near baseline y=-11.885; far baseline y=+11.885.
  Near service line y=-6.40; far service line y=+6.40.

Controls:
  Left click = add point
  U = undo last point
  R = reset points
  ENTER = solve and save (only after 8 points)
  ESC = quit

Outputs:
  court_calibration.json
  court_topdown_validation.png
  court_calibration_overlay.png

Important:
- Choose a frame where all 8 landmarks are visible.
- Click the actual intersections of painted court lines, not player positions.
- The estimated camera intrinsics are approximate unless you have the camera's
  focal length and lens distortion calibration.
"""

import cv2
import json
import numpy as np
import os
import sys

VIDEO_PATH = "dataset.mp4"
FRAME_TIME_SECONDS = 2.0
OUTPUT_JSON = "court_calibration.json"
OUTPUT_TOPDOWN = "court_topdown_validation.png"
OUTPUT_OVERLAY = "court_calibration_overlay.png"

COURT_LENGTH = 23.77
DOUBLES_WIDTH = 10.97
SINGLES_WIDTH = 8.23
HALF_LENGTH = COURT_LENGTH / 2.0
HALF_DOUBLES = DOUBLES_WIDTH / 2.0
HALF_SINGLES = SINGLES_WIDTH / 2.0
SERVICE_Y = 6.40

# Order is critical. Court coordinates are (x, y, z), in metres.
LANDMARKS = [
    ("Near baseline LEFT", (-HALF_DOUBLES, -HALF_LENGTH, 0.0)),
    ("Near baseline RIGHT", ( HALF_DOUBLES, -HALF_LENGTH, 0.0)),
    ("Far baseline LEFT",  (-HALF_DOUBLES,  HALF_LENGTH, 0.0)),
    ("Far baseline RIGHT", ( HALF_DOUBLES,  HALF_LENGTH, 0.0)),
    ("Near service LEFT",  (-HALF_SINGLES, -SERVICE_Y, 0.0)),
    ("Near service RIGHT", ( HALF_SINGLES, -SERVICE_Y, 0.0)),
    ("Far service LEFT",   (-HALF_SINGLES,  SERVICE_Y, 0.0)),
    ("Far service RIGHT",  ( HALF_SINGLES,  SERVICE_Y, 0.0)),
]

# Approximate focal length as a fraction of image width.
# If camera lens metadata is known, replace this estimate.
FOCAL_LENGTH_FACTOR = 1.00

# Top-down output dimensions for visual checking.
TOPDOWN_PIXELS_PER_METRE = 45
TOPDOWN_MARGIN = 40


def get_frame(video_path, seconds):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if fps <= 0:
        fps = 30.0
    frame_index = min(int(seconds * fps), max(0, int(frame_count) - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not read selected frame.")
    return frame, fps, frame_index


class PointPicker:
    def __init__(self, frame):
        self.original = frame.copy()
        self.points = []
        self.window = "Court calibration - click landmarks in listed order"
        # Keep the display at native frame size so mouse clicks map directly
        # to the original video pixel coordinates.
        cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window, self.mouse)

    def mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < len(LANDMARKS):
            self.points.append((int(x), int(y)))

    def draw(self):
        canvas = self.original.copy()
        for i, (x, y) in enumerate(self.points):
            cv2.circle(canvas, (x, y), 7, (0, 255, 255), -1)
            cv2.putText(canvas, str(i + 1), (x + 9, y - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(canvas, str(i + 1), (x + 9, y - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        if len(self.points) < len(LANDMARKS):
            instruction = f"NEXT: {len(self.points)+1}. {LANDMARKS[len(self.points)][0]}"
        else:
            instruction = "8 points selected. Press ENTER to solve, U to undo, R to reset."
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 58), (20, 20, 20), -1)
        cv2.putText(canvas, instruction, (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        cv2.putText(canvas, "Click=add | U=undo | R=reset | ENTER=solve | ESC=quit",
                    (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1)
        return canvas

    def run(self):
        while True:
            cv2.imshow(self.window, self.draw())
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10):  # Enter
                if len(self.points) == len(LANDMARKS):
                    break
            elif key in (ord("u"), ord("U")):
                if self.points:
                    self.points.pop()
            elif key in (ord("r"), ord("R")):
                self.points.clear()
            elif key == 27:
                cv2.destroyAllWindows()
                return None
        cv2.destroyAllWindows()
        return np.array(self.points, dtype=np.float32)


def build_camera_matrix(width, height):
    f = FOCAL_LENGTH_FACTOR * width
    return np.array([
        [f, 0, width / 2.0],
        [0, f, height / 2.0],
        [0, 0, 1]
    ], dtype=np.float64)


def solve_camera_pose(image_points, object_points, K):
    """
    Solve planar PnP candidates. Select a candidate with camera above court
    and lowest reprojection error. This remains approximate because K is guessed.
    """
    candidates = cv2.solvePnPGeneric(
        object_points.astype(np.float64),
        image_points.astype(np.float64),
        K,
        np.zeros((5, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_IPPE
    )

    if not candidates[0]:
        ok, rvec, tvec = cv2.solvePnP(
            object_points, image_points, K, None,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            raise RuntimeError("solvePnP failed.")
        rvecs, tvecs = [rvec], [tvec]
    else:
        rvecs, tvecs = candidates[1], candidates[2]

    choices = []
    for rvec, tvec in zip(rvecs, tvecs):
        R, _ = cv2.Rodrigues(rvec)
        camera_position = -R.T @ tvec.reshape(3, 1)
        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec, K, None
        )
        error = float(np.mean(np.linalg.norm(
            projected.reshape(-1, 2) - image_points, axis=1
        )))
        # Camera must be above the court plane.
        above = float(camera_position[2, 0]) > 0
        choices.append((not above, error, rvec, tvec, R, camera_position))
    choices.sort(key=lambda x: (x[0], x[1]))
    _, error, rvec, tvec, R, camera_position = choices[0]
    return rvec, tvec, R, camera_position, error


def make_topdown(image, image_points):
    # Court plane mapping from image points to top-down court coordinates.
    out_w = int(DOUBLES_WIDTH * TOPDOWN_PIXELS_PER_METRE + 2 * TOPDOWN_MARGIN)
    out_h = int(COURT_LENGTH * TOPDOWN_PIXELS_PER_METRE + 2 * TOPDOWN_MARGIN)

    world_xy = np.array([
        [-HALF_DOUBLES, -HALF_LENGTH],
        [ HALF_DOUBLES, -HALF_LENGTH],
        [-HALF_DOUBLES,  HALF_LENGTH],
        [ HALF_DOUBLES,  HALF_LENGTH],
        [-HALF_SINGLES, -SERVICE_Y],
        [ HALF_SINGLES, -SERVICE_Y],
        [-HALF_SINGLES,  SERVICE_Y],
        [ HALF_SINGLES,  SERVICE_Y],
    ], dtype=np.float32)

    dst = np.empty((len(world_xy), 2), dtype=np.float32)
    dst[:, 0] = TOPDOWN_MARGIN + (world_xy[:, 0] + HALF_DOUBLES) * TOPDOWN_PIXELS_PER_METRE
    # Near baseline at bottom; far baseline at top.
    dst[:, 1] = TOPDOWN_MARGIN + (HALF_LENGTH - world_xy[:, 1]) * TOPDOWN_PIXELS_PER_METRE

    H, inliers = cv2.findHomography(image_points, dst, method=0)
    warped = cv2.warpPerspective(image, H, (out_w, out_h))

    # Draw exact regulation court lines on a separate overlay.
    overlay = warped.copy()
    white = (235, 235, 235)
    def xy_to_px(x, y):
        return (int(TOPDOWN_MARGIN + (x + HALF_DOUBLES) * TOPDOWN_PIXELS_PER_METRE),
                int(TOPDOWN_MARGIN + (HALF_LENGTH - y) * TOPDOWN_PIXELS_PER_METRE))
    def line(a, b, thickness=2):
        cv2.line(overlay, xy_to_px(*a), xy_to_px(*b), white, thickness, cv2.LINE_AA)

    # Court outline and internal lines.
    line((-HALF_DOUBLES, -HALF_LENGTH), (HALF_DOUBLES, -HALF_LENGTH), 3)
    line((-HALF_DOUBLES, HALF_LENGTH), (HALF_DOUBLES, HALF_LENGTH), 3)
    line((-HALF_DOUBLES, -HALF_LENGTH), (-HALF_DOUBLES, HALF_LENGTH), 3)
    line((HALF_DOUBLES, -HALF_LENGTH), (HALF_DOUBLES, HALF_LENGTH), 3)
    line((-HALF_SINGLES, -HALF_LENGTH), (-HALF_SINGLES, HALF_LENGTH), 2)
    line((HALF_SINGLES, -HALF_LENGTH), (HALF_SINGLES, HALF_LENGTH), 2)
    line((-HALF_SINGLES, -SERVICE_Y), (HALF_SINGLES, -SERVICE_Y), 2)
    line((-HALF_SINGLES, SERVICE_Y), (HALF_SINGLES, SERVICE_Y), 2)
    line((0, -SERVICE_Y), (0, SERVICE_Y), 2)
    line((-HALF_DOUBLES, 0), (HALF_DOUBLES, 0), 2)
    return warped, overlay, H


def main():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}. Put this script next to the video "
            "or edit VIDEO_PATH to its full path."
        )

    frame, fps, frame_index = get_frame(VIDEO_PATH, FRAME_TIME_SECONDS)
    h, w = frame.shape[:2]

    print("\nCOURT LANDMARKS - click in this exact order:")
    for i, (name, xyz) in enumerate(LANDMARKS, 1):
        print(f"{i}. {name:28s} -> {xyz}")

    picker = PointPicker(frame)
    image_points = picker.run()
    if image_points is None:
        print("Cancelled.")
        return

    object_points = np.array([p[1] for p in LANDMARKS], dtype=np.float32)
    K = build_camera_matrix(w, h)

    rvec, tvec, R, camera_position, reprojection_error = solve_camera_pose(
        image_points, object_points, K
    )

    topdown, overlay, H = make_topdown(frame, image_points)
    cv2.imwrite(OUTPUT_TOPDOWN, topdown)
    cv2.imwrite(OUTPUT_OVERLAY, overlay)

    # Reprojection coordinates for visual inspection.
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, K, None)
    projected = projected.reshape(-1, 2)
    diagnostic = frame.copy()
    for i, (actual, pred) in enumerate(zip(image_points, projected), 1):
        cv2.circle(diagnostic, tuple(np.round(actual).astype(int)), 7, (0, 255, 0), 2)
        cv2.circle(diagnostic, tuple(np.round(pred).astype(int)), 5, (0, 0, 255), -1)
        cv2.putText(diagnostic, str(i), tuple(np.round(actual).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.imwrite("court_calibration_reprojection.png", diagnostic)

    data = {
        "video_path": VIDEO_PATH,
        "frame_time_seconds": FRAME_TIME_SECONDS,
        "frame_index": int(frame_index),
        "fps": float(fps),
        "image_width": int(w),
        "image_height": int(h),
        "court_dimensions_m": {
            "length": COURT_LENGTH,
            "doubles_width": DOUBLES_WIDTH,
            "singles_width": SINGLES_WIDTH,
            "service_line_from_net": SERVICE_Y
        },
        "landmark_order": [p[0] for p in LANDMARKS],
        "image_points_px": image_points.tolist(),
        "object_points_xyz_m": object_points.tolist(),
        "camera_matrix": K.tolist(),
        "distortion_coefficients": [0, 0, 0, 0, 0],
        "rvec_world_to_camera": rvec.reshape(-1).tolist(),
        "tvec_world_to_camera": tvec.reshape(-1).tolist(),
        "rotation_world_to_camera": R.tolist(),
        "camera_position_world_m": camera_position.reshape(-1).tolist(),
        "mean_reprojection_error_px": reprojection_error,
        "image_to_topdown_homography": H.tolist(),
        "intrinsics_note": (
            "Approximate pinhole intrinsics. Replace focal length and distortion "
            "with calibrated camera values for more accurate pose."
        )
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print("\nCALIBRATION SAVED")
    print("JSON:", OUTPUT_JSON)
    print("Top-down validation:", OUTPUT_TOPDOWN)
    print("Reprojection diagnostic:", "court_calibration_reprojection.png")
    print("Estimated camera position (m):", camera_position.reshape(-1))
    print("Mean reprojection error (pixels):", reprojection_error)
    print("\nInspect court_topdown_validation.png. If the court lines look bent,")
    print("misaligned or stretched, repeat the clicks more accurately.")


if __name__ == "__main__":
    main()
