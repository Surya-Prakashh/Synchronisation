#!/usr/bin/env python3
"""
Camera B: perspective warp + brightness change (no mirroring).

Usage:  python camera_b.py          (reads dataset.mp4, writes camera_b.mp4)
        [--cam X Y Z] [--aim X Y] [--brightness B] [--contrast C] [--gamma G]

How it works
  1. Camera A (your video) is described by a calibrated pinhole + radial-distortion
     model (values below, fitted from the tennis-court lines).
  2. Camera B is placed at a chosen position and aimed at a ground point.
  3. For every pixel of B we cast a ray to the ground plane (Z=0), project that
     ground point into A, and sample A there  -> a pure perspective warp (cv2.remap).
  4. A brightness / contrast / gamma adjustment is applied to the warped frame.
World frame (metres): X across court (0 = left doubles line), Y from near
baseline (0) toward the net (11.89), Z up.  Only the ground plane is geometrically
correct; anything standing up (players, net) is stretched along the ground.
Requires: numpy, opencv-python (and ffmpeg on PATH for H.264 output, optional).
"""
import argparse, shutil, subprocess, os
import numpy as np, cv2

INPUT_VIDEO = "dataset.mp4"          # hardcoded input (place next to this script)
OUTPUT_VIDEO = "camera_b.mp4"
W, H = 832, 464                      # frame size the calibration was made for
CX, CY = W / 2, H / 2
# Camera A: [rvec(3), tvec(3), focal_px, k1, k2]  (world -> camera)
QA = np.array([1.7730219141085808, -0.43185104920810974, 0.7292681238173083,
               -1.1617642806778519, 1.821646736292592, 6.591343860602476,
               701.3659587491238, -0.42277499939524416, 0.16903881426147452])


def look_at(C, T, f):
    """Pose (same layout as QA) of an ideal camera at C looking at T, up = +Z."""
    C, T = np.array(C, float), np.array(T, float)
    z = (T - C) / np.linalg.norm(T - C)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    rv, _ = cv2.Rodrigues(R)
    return np.hstack([rv.ravel(), -R @ C, f, 0.0, 0.0])


def pixel_rays(q, u, v):
    rv, t, f, k1, k2 = q[:3], q[3:6], q[6], q[7], q[8]
    R, _ = cv2.Rodrigues(rv)
    xd, yd = (u - CX) / f, (v - CY) / f
    x, y = xd.copy(), yd.copy()
    for _ in range(12):                      # undo radial distortion
        r2 = x * x + y * y
        s = 1 + k1 * r2 + k2 * r2 * r2
        x, y = xd / s, yd / s
    d = np.stack([x, y, np.ones_like(x)], -1) @ R
    return -R.T @ t, d


def project(P, q):
    rv, t, f, k1, k2 = q[:3], q[3:6], q[6], q[7], q[8]
    R, _ = cv2.Rodrigues(rv)
    c = P @ R.T + t
    x, y = c[..., 0] / c[..., 2], c[..., 1] / c[..., 2]
    r2 = x * x + y * y
    s = 1 + k1 * r2 + k2 * r2 * r2
    return f * x * s + CX, f * y * s + CY, c[..., 2]


def build_maps(qa, qb):
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    C, d = pixel_rays(qb, u, v)
    with np.errstate(all="ignore"):
        s = -C[2] / d[..., 2]                # ray -> ground plane Z=0
    G = C + d * s[..., None]
    ok = np.isfinite(s) & (s > 0)
    mx, my, z = project(np.nan_to_num(G), qa)
    ok &= z > 0
    mx[~ok] = -1; my[~ok] = -1
    return mx.astype(np.float32), my.astype(np.float32)


def adjust(img, brightness, contrast, gamma):
    out = img.astype(np.float32) * contrast + brightness
    out = 255.0 * np.power(np.clip(out, 0, 255) / 255.0, 1.0 / gamma)
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", nargs=3, type=float, default=[-2.5, 12.8, 5.0],
                    help="Camera B position in metres (top-left, beyond the net)")
    ap.add_argument("--aim", nargs=2, type=float, default=[4.8, 5.2],
                    help="Ground point Camera B looks at")
    ap.add_argument("--brightness", type=float, default=12, help="added to pixel values")
    ap.add_argument("--contrast", type=float, default=1.05, help="multiplier")
    ap.add_argument("--gamma", type=float, default=1.1, help=">1 brightens midtones")
    a = ap.parse_args()
    a.input, a.output = INPUT_VIDEO, OUTPUT_VIDEO

    qb = look_at(a.cam, [a.aim[0], a.aim[1], 0], QA[6])
    mx, my = build_maps(QA, qb)

    cap = cv2.VideoCapture(a.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if (int(cap.get(3)), int(cap.get(4))) != (W, H):
        print(f"warning: input is not {W}x{H}; calibration assumes that size")
    tmp = a.output + ".tmp.avi"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        warped = cv2.remap(fr, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        vw.write(adjust(warped, a.brightness, a.contrast, a.gamma))
        n += 1
    vw.release(); cap.release()

    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:v", "libx264",
                        "-crf", "18", "-pix_fmt", "yuv420p", a.output], check=True)
        os.remove(tmp)
    else:
        os.replace(tmp, a.output)
    print(f"wrote {n} frames -> {a.output}")


if __name__ == "__main__":
    main()
