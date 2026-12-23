"""Dynamic ORB visual synchronization with local sequence alignment.

- Estimates alignment from image content only (no PTS / camera timestamps).
- Handles unknown start/end trims (random cuts).
- Handles moderate clock drift using a time-varying correspondence map.
- Handles dropped/duplicated frames and gaps by monotonic sequence alignment.
- Produces a side-by-side video containing the matched overlapping segments.

Install: pip install opencv-python numpy
Run:    python orb_dynamic_sync.py

Expected layout:
  dataset.mp4
  edge_case_videos/*.mp4

The output's CSV offset convention is: offset = time_A - time_B.
Thus positive offset means Camera B's matching content appears earlier in B's
local timeline than the corresponding A frame (equivalent to B having started
later in the shared recording timeline).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

# --------------------------- CONFIGURATION ---------------------------
CAMERA_A_PATH = Path("dataset.mp4")
CAMERA_B_DIR = Path("edge_case_videos")
OUTPUT_DIR = Path("results") / "orb_dynamic"

TARGET_SAMPLE_FPS = 15.0       # adaptive cap below keeps long videos manageable
MAX_SAMPLES_PER_VIDEO = 900
ANALYSIS_WIDTH = 320
ANALYSIS_HEIGHT = 180
CROP_TOP_FRACTION = 0.10       # remove synthetic case labels; set 0 to disable

ORB_FEATURES = 500
ORB_SCALE_FACTOR = 1.2
ORB_LEVELS = 8
LOWE_RATIO = 0.75
MIN_GOOD_MATCHES = 8
MIN_RANSAC_INLIERS = 6
RANSAC_REPROJECTION = 4.0
TEST_BOTH_HORIZONTAL_ORIENTATIONS = True

# Local sequence alignment parameters. Scores are normalized before DP.
MATCH_BASELINE_PERCENTILE = 35
MATCH_REWARD_FLOOR = 0.12
GAP_PENALTY = 0.10
MIN_PATH_POINTS = 8
MIN_PATH_SPAN_SECONDS = 1.0
MAX_GAP_MULTIPLIER = 3.0
OUTPUT_FOURCC = "mp4v"

# A result is ALIGNED only when visual correspondence is strong and covers
# enough of both timelines. Otherwise pairs and the rendered alignment are
# withheld and the result is reported as LOW_CONFIDENCE.
MIN_ALIGNMENT_CONFIDENCE = 0.20


def video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0 or count <= 0:
        raise RuntimeError(f"Invalid video metadata: {path}")
    return {"fps": fps, "frames": count, "width": width, "height": height,
            "duration": count / fps}


def sample_rate(info: dict) -> float:
    return min(TARGET_SAMPLE_FPS, MAX_SAMPLES_PER_VIDEO / info["duration"])


def prep(frame: np.ndarray) -> np.ndarray:
    h, _ = frame.shape[:2]
    y = int(h * CROP_TOP_FRACTION)
    if 0 < y < h - 10:
        frame = frame[y:, :]
    frame = cv2.resize(frame, (ANALYSIS_WIDTH, ANALYSIS_HEIGHT),
                       interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def read_samples(path: Path, info: dict, rate: float):
    cap = cv2.VideoCapture(str(path))
    interval = 1.0 / rate
    next_t = 0.0
    idx = 0
    frames, times = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / info["fps"]
        if t + 1e-9 >= next_t:
            frames.append(prep(frame))
            times.append(t)
            next_t += interval
        idx += 1
    cap.release()
    return frames, np.asarray(times, dtype=np.float64)


def make_orb():
    return cv2.ORB_create(nfeatures=ORB_FEATURES, scaleFactor=ORB_SCALE_FACTOR,
                          nlevels=ORB_LEVELS, edgeThreshold=15, fastThreshold=10)


def extract_features(frames):
    orb = make_orb()
    result = []
    for frame in frames:
        kp, des = orb.detectAndCompute(frame, None)
        result.append((kp or [], des))
    return result


def pair_score(fa, fb, matcher) -> float:
    ka, da = fa
    kb, db = fb
    if da is None or db is None or len(ka) < MIN_GOOD_MATCHES or len(kb) < MIN_GOOD_MATCHES:
        return 0.0
    try:
        pairs = matcher.knnMatch(da, db, k=2)
    except cv2.error:
        return 0.0
    good = [m for pair in pairs if len(pair) >= 2
            for m, n in [pair] if m.distance < LOWE_RATIO * n.distance]
    if len(good) < MIN_GOOD_MATCHES:
        return 0.0
    pa = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pb = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    try:
        _, mask = cv2.findHomography(pa, pb, cv2.RANSAC, RANSAC_REPROJECTION)
    except cv2.error:
        return 0.0
    if mask is None:
        return 0.0
    inliers = int(mask.ravel().sum())
    if inliers < MIN_RANSAC_INLIERS:
        return 0.0
    denom = np.sqrt(max(1, len(ka)) * max(1, len(kb)))
    return float(inliers / denom)


def build_similarity(features_a, features_b, frames_b):
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    flipped = None
    if TEST_BOTH_HORIZONTAL_ORIENTATIONS:
        flipped = extract_features([cv2.flip(f, 1) for f in frames_b])
    sim = np.zeros((len(features_a), len(features_b)), np.float32)
    for i, fa in enumerate(features_a):
        for j, fb in enumerate(features_b):
            score = pair_score(fa, fb, matcher)
            if flipped is not None:
                score = max(score, pair_score(fa, flipped[j], matcher))
            sim[i, j] = score
        if (i + 1) % 25 == 0 or i + 1 == len(features_a):
            print(f"  compared A samples: {i+1}/{len(features_a)}")
    return sim


def local_sequence_alignment(sim: np.ndarray):
    """Smith-Waterman-style local alignment with monotonic frame ordering.

    A diagonal step means a visual correspondence. Horizontal/vertical steps
    tolerate extra frames, dropped frames, or duplicated frames. Local restart
    permits arbitrary leading/trailing cuts.
    """
    positive = sim[sim > 0]
    if positive.size < MIN_PATH_POINTS:                                                                                             
        return [], 0.0
    scale = float(np.percentile(positive, 90))
    if scale <= 1e-12:
        return [], 0.0
    norm = np.clip(sim / scale, 0.0, 1.5)
    baseline = max(MATCH_REWARD_FLOOR, float(np.percentile(norm[norm > 0],
                                                           MATCH_BASELINE_PERCENTILE)))
    reward = norm - baseline

    n, m = sim.shape
    # One score matrix and compact traceback matrix; 0=stop, 1=diag, 2=up, 3=left.
    dp = np.zeros((n + 1, m + 1), np.float32)
    trace = np.zeros((n + 1, m + 1), np.uint8)
    best_val, best_pos = 0.0, (0, 0)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = dp[i-1, j-1] + reward[i-1, j-1]
            up = dp[i-1, j] - GAP_PENALTY
            left = dp[i, j-1] - GAP_PENALTY
            val = max(0.0, diag, up, left)
            dp[i, j] = val
            if val == 0.0:
                trace[i, j] = 0
            elif val == diag:
                trace[i, j] = 1
            elif val == up:
                trace[i, j] = 2
            else:
                trace[i, j] = 3
            if val > best_val:
                best_val, best_pos = float(val), (i, j)

    i, j = best_pos
    path = []
    while i > 0 and j > 0 and trace[i, j] != 0:
        direction = trace[i, j]
        if direction == 1:
            if sim[i-1, j-1] > 0:
                path.append((i-1, j-1, float(sim[i-1, j-1])))
            i -= 1
            j -= 1
        elif direction == 2:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return path, best_val


def split_path(path, times_a, times_b):
    if not path:
        return []
    da = np.median(np.diff(times_a)) if len(times_a) > 1 else 0.1
    db = np.median(np.diff(times_b)) if len(times_b) > 1 else 0.1
    segs, current = [], [path[0]]
    for p in path[1:]:
        prev = current[-1]
        gap_a = times_a[p[0]] - times_a[prev[0]]
        gap_b = times_b[p[1]] - times_b[prev[1]]
        if gap_a > MAX_GAP_MULTIPLIER * da or gap_b > MAX_GAP_MULTIPLIER * db:
            if len(current) >= MIN_PATH_POINTS:
                segs.append(current)
            current = [p]
        else:
            current.append(p)
    if len(current) >= MIN_PATH_POINTS:
        segs.append(current)
    return segs


def robust_linear_fit(x, y):
    """RANSAC-like robust fit y = slope*x + intercept, using residual MAD."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if len(x) < 2:
        return 1.0, float(y[0] - x[0]) if len(x) else 0.0, np.ones(len(x), bool)
    # Initial least-squares fit, followed by iterative MAD-based rejection.
    keep = np.ones(len(x), dtype=bool)
    for _ in range(4):
        if keep.sum() < 2:
            break
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
        residual = y - (slope * x + intercept)
        med = np.median(residual[keep])
        mad = np.median(np.abs(residual[keep] - med))
        threshold = max(0.08, 3.5 * 1.4826 * mad)
        new_keep = np.abs(residual - med) <= threshold
        if new_keep.sum() < 2 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    if keep.sum() >= 2:
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
    return float(slope), float(intercept), keep


def mapping_from_segment(segment, times_a, times_b):
    xa = np.asarray([times_a[p[0]] for p in segment], np.float64)
    yb = np.asarray([times_b[p[1]] for p in segment], np.float64)
    # Collapse repeated A-time coordinates by taking median B time.
    ux, inverse = np.unique(xa, return_inverse=True)
    uy = np.asarray([np.median(yb[inverse == k]) for k in range(len(ux))])
    return ux, uy


def render_segments(path_a, path_b, info_a, info_b, segments, times_a, times_b, out_path):
    """Render the full Camera A timeline, pairing B only across ORB matches."""
    cap_a = cv2.VideoCapture(str(path_a))
    cap_b = cv2.VideoCapture(str(path_b))
    fps_out = info_a["fps"]
    frame_dir = OUTPUT_DIR / "frames" / out_path.stem
    frame_dir.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*OUTPUT_FOURCC),
                             fps_out, (ANALYSIS_WIDTH * 2, ANALYSIS_HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output: {out_path}")
    total = 0

    def seek_to(cap, target):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(target))
        ok, frame = cap.read()
        return (frame if ok else None), int(target)

    # Build A-time correspondence curves, one for each independently aligned
    # segment. Outside their measured span the output deliberately contains A only.
    curves = []
    for seg in segments:
        xa, yb = mapping_from_segment(seg, times_a, times_b)
        if len(xa) >= 2 and xa[-1] > xa[0]:
            curves.append((xa, yb))

    current_a = current_b = -1
    frame_a = frame_b = None
    total_frames = int(np.ceil(info_a["duration"] * fps_out))
    for out_i in range(total_frames):
        ta = out_i / fps_out
        ia = min(out_i, info_a["frames"] - 1)
        if ia != current_a:
            if ia == current_a + 1:
                oka, frame_a = cap_a.read()
            else:
                frame_a, _ = seek_to(cap_a, ia)
                oka = frame_a is not None
            current_a = ia if oka else -1
        if frame_a is None:
            continue

        match_curve = next(((xa, yb) for xa, yb in curves
                            if xa[0] <= ta <= xa[-1]), None)
        va = cv2.cvtColor(prep(frame_a), cv2.COLOR_GRAY2BGR)
        cv2.putText(va, f"Camera A ground truth {ta:.2f}s", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 0), 1, cv2.LINE_AA)
        if match_curve is not None:
            xa, yb = match_curve
            tb = float(np.interp(ta, xa, yb))
            ib = int(np.clip(round(tb * info_b["fps"]), 0, info_b["frames"] - 1))
            if ib != current_b:
                if ib == current_b + 1:
                    okb, frame_b = cap_b.read()
                else:
                    frame_b, _ = seek_to(cap_b, ib)
                    okb = frame_b is not None
                current_b = ib if okb else -1
            if frame_b is not None:
                vb = cv2.cvtColor(prep(frame_b), cv2.COLOR_GRAY2BGR)
                cv2.putText(vb, f"Camera B matched {tb:.2f}s", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 180, 0), 1, cv2.LINE_AA)
                canvas = np.hstack((va, vb))
                state = "SYNCED | Camera A + Camera B"
            else:
                canvas = np.hstack((va, np.zeros_like(va)))
                state = "NON-SYNCED | Camera A ground truth"
        else:
            canvas = np.hstack((va, np.zeros_like(va)))
            state = "NON-SYNCED | Camera A ground truth"
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(canvas, state, (8, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(canvas)
        cv2.imwrite(str(frame_dir / f"frame_{out_i:06d}.png"), canvas)
        total += 1
    writer.release()
    cap_a.release()
    cap_b.release()
    return total


def render_camera_a_only(path_a, info_a, out_path):
    """Write the ground-truth Camera A view when ORB finds no reliable match."""
    cap_a = cv2.VideoCapture(str(path_a))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*OUTPUT_FOURCC),
                             info_a["fps"], (ANALYSIS_WIDTH * 2, ANALYSIS_HEIGHT))
    if not cap_a.isOpened() or not writer.isOpened():
        cap_a.release()
        writer.release()
        raise RuntimeError(f"Cannot create Camera A ground-truth video: {out_path}")
    frame_dir = OUTPUT_DIR / "frames" / out_path.stem
    frame_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for index in range(info_a["frames"]):
        ok, frame = cap_a.read()
        if not ok:
            break
        view = cv2.cvtColor(prep(frame), cv2.COLOR_GRAY2BGR)
        canvas = np.hstack((view, np.zeros_like(view)))
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(canvas, "LOW CONFIDENCE | Camera A ground truth", (8, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(canvas)
        cv2.imwrite(str(frame_dir / f"frame_{index:06d}.png"), canvas)
        total += 1
    cap_a.release()
    writer.release()
    return total


def process_case(path_a: Path, path_b: Path, info_a: dict):
    info_b = video_info(path_b)
    rate = min(sample_rate(info_a), sample_rate(info_b))
    print(f"\n--- {path_b.name} ---")
    print(f"Sampling at {rate:.2f} Hz; A={info_a['duration']:.2f}s, B={info_b['duration']:.2f}s")
    frames_a, times_a = read_samples(path_a, info_a, rate)
    frames_b, times_b = read_samples(path_b, info_b, rate)
    feat_a, feat_b = extract_features(frames_a), extract_features(frames_b)
    print("Building visual similarity matrix...")
    sim = build_similarity(feat_a, feat_b, frames_b)
    print("Finding monotonic visual sequence alignment...")
    path, dp_score = local_sequence_alignment(sim)
    segments = split_path(path, times_a, times_b)
    if not segments:
        out_path = OUTPUT_DIR / f"{path_b.stem}_dynamic_orb_split.mp4"
        written = render_camera_a_only(path_a, info_a, out_path)
        return {"case": path_b.name, "status": "LOW_CONFIDENCE",
                "sample_rate_hz": rate, "sampled_a": len(times_a),
                "sampled_b": len(times_b), "matched_pairs": 0,
                "segments": 0, "confidence": 0.0,
                "confidence_threshold": MIN_ALIGNMENT_CONFIDENCE,
                "segment_details": [], "output_video": str(out_path), "output_frames": written}

    rows = []
    inlier_ratios = []
    for number, seg in enumerate(segments, 1):
        xa, yb = mapping_from_segment(seg, times_a, times_b)
        slope, intercept, inliers = robust_linear_fit(xa, yb)
        offset_start = float(xa[0] - yb[0])
        offset_end = float(xa[-1] - yb[-1])
        drift_ppm = float((slope - 1.0) * 1_000_000)
        inlier_ratios.append(float(inliers.sum()) / max(1, len(inliers)))
        rows.append({"segment": number, "start_a_s": float(xa[0]), "end_a_s": float(xa[-1]),
                     "start_b_s": float(yb[0]), "end_b_s": float(yb[-1]),
                     "offset_start_a_minus_b_s": offset_start,
                     "offset_end_a_minus_b_s": offset_end,
                     "b_time_per_a_time_slope": slope, "drift_ppm_estimate": drift_ppm,
                     "fit_inliers": int(inliers.sum()), "correspondences": len(seg)})
    all_pairs = sum(len(s) for s in segments)
    first, last = segments[0][0], segments[-1][-1]
    mean_score = float(np.mean([p[2] for s in segments for p in s]))
    coverage = all_pairs / max(1, min(len(times_a), len(times_b)))
    median_inlier_ratio = float(np.median(inlier_ratios)) if inlier_ratios else 0.0
    confidence = float(mean_score * coverage * median_inlier_ratio)

    if confidence < MIN_ALIGNMENT_CONFIDENCE:
        out_path = OUTPUT_DIR / f"{path_b.stem}_dynamic_orb_split.mp4"
        written = render_camera_a_only(path_a, info_a, out_path)
        return {
            "case": path_b.name,
            "status": "LOW_CONFIDENCE",
            "sample_rate_hz": rate,
            "sampled_a": len(times_a),
            "sampled_b": len(times_b),
            "matched_pairs": 0,
            "segments": 0,
            "first_offset_a_minus_b_s": 0.0,
            "last_offset_a_minus_b_s": 0.0,
            "mean_pair_score": mean_score,
            "dp_alignment_score": float(dp_score),
            "confidence": confidence,
            "segment_details": [],
            "output_video": str(out_path),
            "output_frames": written,
        }

    out_path = OUTPUT_DIR / f"{path_b.stem}_dynamic_orb_split.mp4"
    written = render_segments(path_a, path_b, info_a, info_b, segments, times_a, times_b, out_path)
    return {"case": path_b.name, "status": "ALIGNED", "sample_rate_hz": rate,
            "sampled_a": len(times_a), "sampled_b": len(times_b),
            "matched_pairs": all_pairs, "segments": len(segments),
            "first_offset_a_minus_b_s": float(times_a[first[0]] - times_b[first[1]]),
            "last_offset_a_minus_b_s": float(times_a[last[0]] - times_b[last[1]]),
            "mean_pair_score": mean_score, "dp_alignment_score": float(dp_score),
            "confidence": confidence,
            "segment_details": rows, "output_video": str(out_path), "output_frames": written}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not CAMERA_A_PATH.exists():
        raise FileNotFoundError(f"Camera A not found: {CAMERA_A_PATH.resolve()}")
    if not CAMERA_B_DIR.exists():
        raise FileNotFoundError(f"Camera B folder not found: {CAMERA_B_DIR.resolve()}")
    info_a = video_info(CAMERA_A_PATH)
    videos = sorted(CAMERA_B_DIR.glob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"No MP4 files in {CAMERA_B_DIR.resolve()}")
    print("DYNAMIC ORB VISUAL SYNCHRONIZATION")
    print(f"Camera A: {CAMERA_A_PATH} ({info_a['duration']:.2f}s, {info_a['fps']:.3f} FPS)")
    print(f"Camera B cases: {len(videos)}")
    results = []
    for i, video in enumerate(videos, 1):
        print(f"\n[{i}/{len(videos)}] Processing {video.name}")
        try:
            result = process_case(CAMERA_A_PATH, video, info_a)
        except Exception as exc:
            result = {"case": video.name, "status": "ERROR", "error": str(exc)}
            print(f"ERROR: {exc}")
        results.append(result)
        print(f"Result: {result['status']} | matches={result.get('matched_pairs', 0)} | segments={result.get('segments', 0)}")
        if "confidence" in result:
            print(f"  Confidence={result['confidence']:.4f} | threshold={MIN_ALIGNMENT_CONFIDENCE:.4f}")
        for detail in result.get("segment_details", []):
            print("  Segment {segment}: A {start_a_s:.2f}-{end_a_s:.2f}s | "
                  "B {start_b_s:.2f}-{end_b_s:.2f}s | drift {drift_ppm_estimate:+.1f} ppm".format(**detail))
    csv_path = OUTPUT_DIR / "orb_dynamic_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["case", "status", "sample_rate_hz", "sampled_a", "sampled_b",
                  "matched_pairs", "segments", "first_offset_a_minus_b_s",
                  "last_offset_a_minus_b_s", "mean_pair_score", "dp_alignment_score",
                  "confidence", "confidence_threshold", "output_video", "output_frames", "error"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            row = {k: r.get(k, "") for k in fields}
            row["confidence_threshold"] = MIN_ALIGNMENT_CONFIDENCE
            w.writerow(row)
    details_path = OUTPUT_DIR / "orb_dynamic_segment_details.csv"
    with details_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["case", "segment", "start_a_s", "end_a_s", "start_b_s", "end_b_s",
                  "offset_start_a_minus_b_s", "offset_end_a_minus_b_s",
                  "b_time_per_a_time_slope", "drift_ppm_estimate", "fit_inliers", "correspondences"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            for d in r.get("segment_details", []):
                w.writerow({"case": r["case"], **d})
    print(f"\nSaved results: {csv_path.resolve()}")
    print(f"Saved segment diagnostics: {details_path.resolve()}")
    print(f"Videos: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
