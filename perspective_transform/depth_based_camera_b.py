"""
Depth-based 2.5D virtual-camera transformation for a tennis video.

Input:
    dataset(1).mp4

Outputs:
    camera_b_depth_view.mp4
    depth_preview.png
    camera_b_comparison.png

IMPORTANT:
- This creates an approximate novel view from monocular depth.
- It cannot create a true 180-degree opposite-end view from one fixed camera.
- Increase YAW_DEG gradually (e.g. 10 -> 20 -> 30). Large angles create holes
  and distortions because hidden surfaces are not present in the source video.
"""

import os
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


# ---------------- CONFIGURATION ----------------

INPUT_VIDEO = "dataset.mp4"
OUTPUT_VIDEO = "camera_b_only.mp4"
COMPARISON_VIDEO = "camera_b_depth_comparison.mp4"

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

# Start conservatively. This is a shifted viewpoint, NOT a 180-degree rotation.
YAW_DEG = 18.0             # Try 10, 18, then 25 degrees
CAMERA_SHIFT = 0.12        # Horizontal translation relative to scene depth
PITCH_DEG = 0.0            # Small up/down camera rotation, e.g. -5 or +5

# Depth-to-3D approximation. These are relative scene units, not metres.
NEAR_DEPTH = 1.0
FAR_DEPTH = 5.0

# Inference device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------------------------


def load_depth_model():
    print(f"Loading {MODEL_ID} on {DEVICE} ...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
    model = model.to(DEVICE).eval()
    return processor, model


@torch.inference_mode()
def estimate_depth(frame_bgr, processor, model):
    """Return a depth map resized to the original frame size."""
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    outputs = model(**inputs)
    predicted = outputs.predicted_depth
    depth = torch.nn.functional.interpolate(
        predicted.unsqueeze(1),
        size=(h, w),
        mode="bicubic",
        align_corners=False
    ).squeeze().float().cpu().numpy()

    # Normalize robustly. Depth Anything's output is relative, not metric.
    lo, hi = np.percentile(depth, [2, 98])
    depth = np.clip((depth - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    return depth


def depth_reproject(frame, depth01, yaw_deg, pitch_deg, camera_shift):
    """
    Back-project pixels to an approximate 3D point cloud, move the virtual
    camera, then forward-project points with a z-buffer.
    """
    h, w = frame.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Approximate pinhole camera intrinsics.
    fx = 0.95 * w
    fy = 0.95 * w
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0

    # Depth map is relative. We assume larger normalized values are farther.
    z = NEAR_DEPTH + depth01 * (FAR_DEPTH - NEAR_DEPTH)

    # Back-project image pixels into approximate camera coordinates.
    X = (xx - cx) * z / fx
    Y = (yy - cy) * z / fy
    Z = z

    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)

    # Rotate the scene relative to the virtual camera.
    X1 = np.cos(yaw) * X + np.sin(yaw) * Z
    Z1 = -np.sin(yaw) * X + np.cos(yaw) * Z

    Y2 = np.cos(pitch) * Y - np.sin(pitch) * Z1
    Z2 = np.sin(pitch) * Y + np.cos(pitch) * Z1

    # Move the virtual camera sideways. Translation is in relative depth units.
    X2 = X1 - camera_shift * np.median(Z)

    valid = Z2 > 0.05
    u = np.zeros_like(X2, dtype=np.float32)
    v = np.zeros_like(Y2, dtype=np.float32)
    u[valid] = fx * X2[valid] / Z2[valid] + cx
    v[valid] = fy * Y2[valid] / Z2[valid] + cy

    ui = np.rint(u).astype(np.int32)
    vi = np.rint(v).astype(np.int32)
    valid &= (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)

    # Forward splat with a z-buffer: keep the closest point at each output pixel.
    src_indices = np.flatnonzero(valid)
    dst_indices = vi.ravel()[src_indices] * w + ui.ravel()[src_indices]
    z_values = Z2.ravel()[src_indices]

    z_buffer = np.full(h * w, np.inf, dtype=np.float32)
    np.minimum.at(z_buffer, dst_indices, z_values)

    # Keep points close to the nearest depth at each destination pixel.
    nearest = z_buffer[dst_indices]
    keep = z_values <= nearest + 1e-4
    src_indices = src_indices[keep]
    dst_indices = dst_indices[keep]

    output = np.zeros((h * w, 3), dtype=np.uint8)
    output[dst_indices] = frame.reshape(-1, 3)[src_indices]
    output = output.reshape(h, w, 3)

    # Identify holes and fill modest gaps. Large disocclusions cannot be recovered.
    mask = (np.isfinite(z_buffer).reshape(h, w)).astype(np.uint8) * 255
    holes = cv2.bitwise_not(mask)

    # Inpaint only small/moderate holes; large holes remain an inherent limitation.
    output = cv2.inpaint(output, holes, 3, cv2.INPAINT_TELEA)

    return output, depth01


def make_side_by_side(a, b):
    return np.hstack([a, b])


def main():
    if not os.path.exists(INPUT_VIDEO):
        raise FileNotFoundError(
            f"Cannot find {INPUT_VIDEO}. Put this script in the same folder "
            "as your input video or change INPUT_VIDEO."
        )

    processor, model = load_depth_model()

    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {INPUT_VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))
    comparison_writer = cv2.VideoWriter(
        COMPARISON_VIDEO, fourcc, fps, (width * 2, height)
    )
    if not writer.isOpened() or not comparison_writer.isOpened():
        raise RuntimeError("Could not create output video(s).")

    print(f"Input: {width}x{height}, {fps:.3f} FPS, {frame_count} frames")
    print(f"Virtual camera yaw: {YAW_DEG} degrees")
    print("Processing frames...")

    frame_index = 0
    saved_depth_preview = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        depth = estimate_depth(frame, processor, model)
        transformed, _ = depth_reproject(
            frame,
            depth,
            yaw_deg=YAW_DEG,
            pitch_deg=PITCH_DEG,
            camera_shift=CAMERA_SHIFT
        )

        # Label the two views for easier inspection.
        left = frame.copy()
        right = transformed.copy()
        cv2.putText(left, "CAMERA A - ORIGINAL", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(right, "CAMERA B - DEPTH VIEW", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        writer.write(transformed)
        comparison_writer.write(make_side_by_side(left, right))

        if not saved_depth_preview:
            depth_vis = (depth * 255).astype(np.uint8)
            depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
            cv2.imwrite("depth_preview.png", depth_vis)
            cv2.imwrite(
                "camera_b_comparison.png",
                make_side_by_side(frame, transformed)
            )
            saved_depth_preview = True

        frame_index += 1
        if frame_index % 25 == 0:
            print(f"Processed {frame_index}/{frame_count} frames")

    cap.release()
    writer.release()
    comparison_writer.release()

    print("\nFinished.")
    print(f"Camera B video: {OUTPUT_VIDEO}")
    print(f"Side-by-side comparison: {COMPARISON_VIDEO}")
    print("Depth map: depth_preview.png")
    print("Comparison: camera_b_comparison.png")
    print(
        "\nNote: This is an approximate depth-based novel view. "
        "It is not a true opposite-end recording."
    )


if __name__ == "__main__":
    main()
