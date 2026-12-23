"""
Generate exactly 22 edge-case MP4 videos from Camera B (the flipped video).

Input:
    flipped_video.mp4   # Camera B source

Output:
    edge_case_videos/
        01_fixed_timing_offset.mp4
        ...
        22_long_duration_test.mp4
        ground_truth.json

Install:
    pip install opencv-python numpy

Run:
    python generate_camera_b_edge_cases.py

Important:
- Every output is an MP4 derived from Camera B.
- Camera A is not modified or required by this generator.
- OpenCV writes constant-frame-rate MP4s. Timestamp faults are represented
  through frame-sequence/timing symptoms and documented in ground_truth.json.
  For true arbitrary MP4 presentation-timestamp (PTS) editing, use FFmpeg or
  a timestamp-aware muxer.
- "Corrupt/incomplete" is represented as a playable MP4 with a damaged-looking
  section and an early recording cut. The MP4 container itself remains playable.
"""

from pathlib import Path
import cv2
import numpy as np
import json
import random
import shutil

# --------------------------- CONFIGURATION ---------------------------

INPUT_VIDEO = Path("tennis_perspective_transformed.mp4")
OUTPUT_DIR = Path("edge_case_videos")
SEED = 32

OFFSET_FRAMES = 12
DRIFT_PPM = 100000
LONG_TEST_SECONDS = 120

random.seed(SEED)
np.random.seed(SEED)


# --------------------------- HELPERS ---------------------------

def load_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open Camera B video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError("Camera B contains no decodable frames.")

    return frames, float(fps)


def write_mp4(path, frames, fps, size=None):
    if not frames:
        raise ValueError(f"No frames supplied for {path}")

    if size is None:
        h, w = frames[0].shape[:2]
        size = (w, h)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        size
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create MP4: {path}")

    width, height = size
    for frame in frames:
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, size)
        writer.write(frame)
    writer.release()

    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"MP4 was not created correctly: {path}")


def resize_frame(frame, width, height):
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def build_markers(number, parameters, frame_count):
    """Return output-frame positions and readable labels for injected events."""
    p = parameters or {}
    markers = []

    def add(index, label):
        if frame_count:
            index = max(0, min(int(index), frame_count - 1))
            markers.append((index, label))

    if number == 1:
        add(0, f"START OFFSET: first {p.get('removed_initial_frames')} source frames removed")
    elif number == 2:
        add(0, f"RANDOM START OFFSET: {p.get('removed_initial_frames')} frames removed")
    elif number == 3:
        add(0, f"CLOCK DRIFT INJECTED: {p.get('drift_ppm')} ppm")
        add(frame_count - 1, "DRIFT ACCUMULATES TOWARD END")
    elif number == 4:
        for i in p.get("skipped_source_indices", [])[:12]:
            add(i, f"FRAME SKIPPED near source frame {i}")
        for i in p.get("repeated_source_indices", [])[:12]:
            add(i, f"FRAME REPEATED from source frame {i}")
    elif number == 5:
        dropped = p.get("dropped_source_frame_indices", [])
        for i in dropped[:20]:
            out_i = i - sum(1 for d in dropped if d < i)
            add(max(0, out_i - 1), f"DROPPED SOURCE FRAME: #{i}")
    elif number == 6:
        for i in p.get("duplicated_after_source_indices", [])[:20]:
            prior = sum(1 for d in p.get("duplicated_after_source_indices", []) if d < i)
            add(i + prior, f"DUPLICATED FRAME: source frame #{i}")
    elif number == 7:
        for pair in p.get("swapped_frame_pairs", [])[:20]:
            add(pair[0], f"OUT OF ORDER: frames {pair[0]} and {pair[1]} swapped")
    elif number == 8:
        add(max(0, p.get("missing_source_frame_index", 1) - 1),
            f"MISSING TIME SAMPLE near source frame #{p.get('missing_source_frame_index')}")
    elif number == 9:
        add(p.get("simulated_reset_at_frame", frame_count // 2),
            "TIMESTAMP RESET SIMULATED HERE")
    elif number == 10:
        for event in p.get("timestamp_anomaly_events", [])[:20]:
            add(event["source_index"], f"TIMESTAMP ANOMALY: {event['event']}")
    elif number == 11:
        add(0, f"RECORDING START TRIMMED: {p.get('start_trim_frames')} frames")
        add(frame_count - 1, f"RECORDING END TRIMMED: {p.get('end_trim_frames')} frames")
    elif number == 12:
        add(0, f"RANDOM CUT START: source frame {p.get('source_start_frame')}")
        add(frame_count - 1, f"RANDOM CUT END: source frame {p.get('source_end_frame_exclusive')}")
    elif number == 13:
        lengths = p.get("segment_lengths_frames", [])
        running = 0
        for j, length in enumerate(lengths[:-1], start=1):
            running += length
            add(running, f"SEGMENT BOUNDARY: segment {j} ends")
    elif number in (14, 16):
        interval = p.get("missing_source_interval") or p.get("interruption_source_interval")
        if interval:
            add(interval[0], f"{'MISSING SEGMENT' if number == 14 else 'RECORDING INTERRUPTION'} START")
            add(max(0, interval[0] - 1), f"GAP: source frames {interval[0]}-{interval[1]-1} absent")
    elif number == 15:
        interval = p.get("repeated_source_interval")
        if interval:
            add(interval[0], f"OVERLAP START: source interval {interval[0]}-{interval[1]-1} repeats")
            add(interval[1], "OVERLAPPING FOOTAGE REPEATED HERE")
    elif number == 17:
        add(frame_count - 1, "CAMERA B RECORDING ENDS EARLY")
    elif number == 18:
        add(0, f"RESOLUTION CHANGED: {p.get('source_resolution')} -> {p.get('output_resolution')}")
    elif number == 19:
        add(0, "IMAGE DEGRADED: blur + lower contrast + noise")
    elif number == 20:
        black = p.get("black_interval")
        frozen = p.get("frozen_interval")
        if black:
            add(black[0], "BLACK FRAMES BEGIN")
            add(max(0, black[1] - 1), "BLACK FRAME INTERVAL ENDS")
        if frozen:
            add(frozen[0], "FROZEN FRAME BEGINS")
            add(max(0, frozen[1] - 1), "FROZEN FRAME INTERVAL ENDS")
    elif number == 21:
        interval = p.get("corrupted_visual_interval")
        if interval:
            add(interval[0], "CORRUPTED IMAGE BLOCKS BEGIN")
            add(max(0, interval[1] - 1), "CORRUPTED IMAGE BLOCKS END")
        add(frame_count - 1, "INCOMPLETE RECORDING: FILE CUT EARLY")
    elif number == 22:
        add(0, f"LONG TEST: {p.get('drift_ppm')} ppm drift injected")
        add(frame_count - 1, "LONG-DURATION DRIFT: END OF RECORDING")

    return markers


def annotate_frames(frames, number, name, markers):
    """Burn a case label and event callouts into every output frame."""
    result = []
    for frame_index, frame in enumerate(frames):
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        # Persistent case label.
        cv2.rectangle(canvas, (0, 0), (w, 34), (0, 0, 0), -1)
        title = f"EDGE CASE {number:02d}/22 | {name.replace('_', ' ').upper()}"
        cv2.putText(canvas, title[:100], (10, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1,
                    cv2.LINE_AA)

        # Show event marker for 24 frames so it is readable during playback.
        active = [label for marker_index, label in markers
                  if marker_index <= frame_index < marker_index + 24]
        if active:
            y = h - 14
            for label in reversed(active[-3:]):
                cv2.putText(canvas, label[:110], (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2,
                            cv2.LINE_AA)
                y -= 23

        result.append(canvas)
    return result


def save_case(number, name, frames, fps, description, parameters=None,
              output_size=None):
    filename = f"{number:02d}_{name}.mp4"
    path = OUTPUT_DIR / filename
    markers = build_markers(number, parameters or {}, len(frames))
    visible_frames = annotate_frames(frames, number, name, markers)
    write_mp4(path, visible_frames, fps, output_size)
    CASES.append({
        "case": number,
        "name": name,
        "file": filename,
        "description": description,
        "fps_written": fps,
        "frame_count": len(frames),
        "duration_seconds_approx": len(frames) / fps,
        "parameters": parameters or {},
        "visible_event_annotations": [
            {"output_frame_index": idx, "label": label}
            for idx, label in markers
        ],
        "annotation_note": "Case title is burned into every frame; event labels appear near injected locations."
    })
    print(f"[{number:02d}/22] Created {filename} ({len(frames)} frames)")


def noise_frame(frame, sigma=18):
    noise = np.random.normal(0, sigma, frame.shape).astype(np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def make_black(frame):
    return np.zeros_like(frame)


def ensure_minimum(frames, original):
    return frames if len(frames) >= 2 else original[:2]


# --------------------------- MAIN ---------------------------

def main():
    global CASES
    CASES = []

    if not INPUT_VIDEO.exists():
        raise FileNotFoundError(
            "Missing flipped_video.mp4. Put it in the same folder as this script."
        )

    source, fps = load_video(INPUT_VIDEO)
    n = len(source)
    h, w = source[0].shape[:2]

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    print(f"Camera B source: {INPUT_VIDEO}")
    print(f"Frames: {n} | FPS: {fps:.3f} | Resolution: {w}x{h}")
    print("Generating 22 Camera B edge-case videos...\n")

    # 01. Fixed timing offset: initial section removed from B.
    k = min(OFFSET_FRAMES, max(1, n // 4))
    save_case(1, "fixed_timing_offset", ensure_minimum(source[k:], source), fps,
              "Camera B starts later than the reference timeline.",
              {"removed_initial_frames": k, "nominal_offset_seconds": k / fps})

    # 02. Random start-time difference.
    k = random.randint(1, max(1, min(30, n // 5)))
    save_case(2, "random_start_time_difference",
              ensure_minimum(source[k:], source), fps,
              "Camera B has a randomly selected start-time trim.",
              {"random_seed": SEED, "removed_initial_frames": k,
               "nominal_offset_seconds": k / fps})

    # 03. Clock drift: resample the sequence with a slightly different clock.
    rate = 1.0 + DRIFT_PPM / 1_000_000.0
    idx = np.minimum((np.arange(n) * rate).astype(int), n - 1)
    drifted = [source[i] for i in idx]
    save_case(3, "clock_drift", drifted, fps,
              "Camera B frame selection gradually runs at a different clock rate.",
              {"drift_ppm": DRIFT_PPM, "clock_rate_factor": rate,
               "note": "Simulated by frame resampling; output MP4 is CFR."})

    # 04. Frame-rate variation: periodic frame repeats and skips.
    variable = []
    repeats = []
    skips = []
    for i, frame in enumerate(source):
        phase = np.sin(i / 9.0)
        if phase < -0.88:
            skips.append(i)
            continue
        variable.append(frame)
        if phase > 0.88:
            variable.append(frame.copy())
            repeats.append(i)
    save_case(4, "frame_rate_variation", ensure_minimum(variable, source), fps,
              "Unstable cadence represented by periodic frame skips and repeats.",
              {"skipped_source_indices": skips, "repeated_source_indices": repeats,
               "note": "Variable cadence is represented in the frame sequence."})

    # 05. Dropped frames.
    count = min(max(1, n // 30), max(1, n - 2))
    dropped = sorted(random.sample(range(n), count))
    dropped_set = set(dropped)
    frames = [f for i, f in enumerate(source) if i not in dropped_set]
    save_case(5, "dropped_frames", frames, fps,
              "Selected Camera B frames are removed.",
              {"dropped_source_frame_indices": dropped})

    # 06. Duplicated frames.
    duplicate_at = list(range(5, n, max(8, n // 10)))
    frames = []
    for i, frame in enumerate(source):
        frames.append(frame)
        if i in duplicate_at:
            frames.append(frame.copy())
    save_case(6, "duplicated_frames", frames, fps,
              "Selected Camera B frames are duplicated.",
              {"duplicated_after_source_indices": duplicate_at})

    # 07. Out-of-order frames.
    frames = list(source)
    swaps = []
    step = max(12, n // 8)
    for i in range(3, n - 1, step):
        frames[i], frames[i + 1] = frames[i + 1], frames[i]
        swaps.append([i, i + 1])
    save_case(7, "out_of_order_frames", frames, fps,
              "Neighboring frame pairs are swapped.",
              {"swapped_frame_pairs": swaps})

    # 08. Missing timestamp symptom: remove a frame and record missing-time event.
    missing_index = min(max(1, n // 3), n - 2)
    frames = [f for i, f in enumerate(source) if i != missing_index]
    save_case(8, "missing_timestamp", frames, fps,
              "A frame/time sample is absent, creating a temporal gap symptom.",
              {"missing_source_frame_index": missing_index,
               "note": "Actual MP4 PTS are not rewritten by OpenCV."})

    # 09. Timestamp reset symptom: splice a second section whose timeline restarts.
    split = max(1, n // 2)
    reset_frames = source[:split] + source[split:]
    save_case(9, "timestamp_reset", reset_frames, fps,
              "Represents a recorder timestamp reset at the midpoint; pixels are retained.",
              {"simulated_reset_at_frame": split,
               "note": "Reset is represented in metadata; MP4 timestamps remain monotonic."})

    # 10. Inconsistent timestamp symptom: irregular repeated/skipped samples.
    frames = []
    events = []
    for i, frame in enumerate(source):
        frames.append(frame)
        if i % max(7, n // 9) == 0 and i > 0:
            frames.append(frame.copy())
            events.append({"source_index": i, "event": "duplicate"})
        elif i % max(11, n // 7) == 0 and i > 0:
            events.append({"source_index": i, "event": "gap"})
    save_case(10, "inconsistent_timestamps", frames, fps,
              "Irregular sample intervals simulate inconsistent timestamp progression.",
              {"timestamp_anomaly_events": events,
               "note": "MP4 PTS remain CFR; anomaly is represented by frame cadence."})

    # 11. Different recording boundaries: trim beginning and end.
    start_trim = min(max(1, n // 12), max(1, n - 2))
    end_trim = min(max(1, n // 12), max(1, n - start_trim - 1))
    frames = source[start_trim:n - end_trim]
    save_case(11, "different_recording_boundaries", ensure_minimum(frames, source),
              fps, "Camera B begins later and ends earlier than Camera A.",
              {"start_trim_frames": start_trim, "end_trim_frames": end_trim})

    # 12. Random file cut: choose a random contiguous recording interval.
    cut_start = random.randint(0, max(0, n // 4))
    cut_end = random.randint(max(cut_start + 2, n * 3 // 4), n)
    frames = source[cut_start:cut_end]
    save_case(12, "random_file_cut", ensure_minimum(frames, source), fps,
              "Camera B file contains a randomly selected contiguous portion.",
              {"source_start_frame": cut_start, "source_end_frame_exclusive": cut_end})

    # 13. Different segment lengths: concatenate segments of unequal duration.
    a = max(1, n // 5)
    b = max(a + 1, min(n, n * 4 // 5))
    frames = source[:a] + source[a:b] + source[b:]
    save_case(13, "different_segment_lengths", frames, fps,
              "Camera B is represented as unequal recording segments joined together.",
              {"segment_lengths_frames": [a, b - a, n - b]})

    # 14. Missing segment: remove a middle interval.
    lo = n // 3
    hi = min(n - 1, lo + max(1, n // 10))
    frames = source[:lo] + source[hi:]
    save_case(14, "missing_segment", frames, fps,
              "A continuous middle interval is absent from Camera B.",
              {"missing_source_interval": [lo, hi], "removed_frames": hi - lo})

    # 15. Overlapping segments: repeat a middle interval.
    lo = n // 3
    hi = min(n, lo + max(1, n // 10))
    frames = source[:hi] + source[lo:hi] + source[hi:]
    save_case(15, "overlapping_segments", frames, fps,
              "A section of footage is repeated to simulate overlapping files.",
              {"repeated_source_interval": [lo, hi]})

    # 16. Recording interruption: stop and resume after a gap.
    lo = n // 2
    hi = min(n - 1, lo + max(1, n // 12))
    frames = source[:lo] + source[hi:]
    save_case(16, "recording_interruption", frames, fps,
              "Camera B stops recording temporarily and resumes after missing footage.",
              {"interruption_source_interval": [lo, hi]})

    # 17. Unequal clip length: Camera B has a shorter recording.
    end = max(2, int(n * 0.65))
    save_case(17, "unequal_clip_length", source[:end], fps,
              "Camera B recording is shorter than the reference recording.",
              {"camera_b_frame_count": end, "source_frame_count": n})

    # 18. Video format differences: lower resolution output.
    half = [resize_frame(f, max(2, w // 2), max(2, h // 2)) for f in source]
    save_case(18, "resolution_difference", half, fps,
              "Camera B is encoded at half the source width and height.",
              {"source_resolution": [w, h],
               "output_resolution": [max(2, w // 2), max(2, h // 2)]},
              output_size=(max(2, w // 2), max(2, h // 2)))

    # 19. Image degradation: blur, lower contrast, and noise.
    degraded = []
    for frame in source:
        x = cv2.GaussianBlur(frame, (7, 7), 1.8)
        x = cv2.convertScaleAbs(x, alpha=0.65, beta=18)
        degraded.append(noise_frame(x, sigma=8))
    save_case(19, "image_degradation", degraded, fps,
              "Camera B has blur, reduced contrast, and image noise.",
              {"effects": ["gaussian_blur", "contrast_reduction", "gaussian_noise"]})

    # 20. Temporary visual faults: black and frozen intervals.
    faulty = list(source)
    black_start = n // 4
    black_end = min(n, black_start + max(1, n // 15))
    freeze_start = n // 2
    freeze_end = min(n, freeze_start + max(1, n // 15))
    for i in range(black_start, black_end):
        faulty[i] = make_black(source[i])
    freeze_frame = source[freeze_start].copy()
    for i in range(freeze_start, freeze_end):
        faulty[i] = freeze_frame.copy()
    save_case(20, "black_and_frozen_frames", faulty, fps,
              "Camera B contains a black interval and a frozen-frame interval.",
              {"black_interval": [black_start, black_end],
               "frozen_interval": [freeze_start, freeze_end]})

    # 21. Corrupt/incomplete recording: playable MP4 with a damaged-looking
    # interval and an early stop, avoiding an unreadable MP4 container.
    damaged = list(source[:max(2, int(n * 0.85))])
    damage_start = max(0, len(damaged) // 3)
    damage_end = min(len(damaged), damage_start + max(1, len(damaged) // 12))
    for i in range(damage_start, damage_end):
        frame = damaged[i].copy()
        # Simulate visible block corruption with random macroblocks.
        bh, bw = max(4, h // 8), max(4, w // 8)
        for _ in range(12):
            x = random.randrange(0, max(1, w - bw + 1))
            y = random.randrange(0, max(1, h - bh + 1))
            frame[y:y + bh, x:x + bw] = np.random.randint(
                0, 256, (bh, bw, 3), dtype=np.uint8
            )
        damaged[i] = frame
    save_case(21, "corrupt_incomplete_recording", damaged, fps,
              "Playable file with a visibly corrupted interval and early recording cut.",
              {"corrupted_visual_interval": [damage_start, damage_end],
               "retained_source_fraction": 0.85,
               "note": "Container remains playable; this is not a deliberately broken MP4 bitstream."})

    # 22. Long-duration test: repeat Camera B and apply a small cumulative
    # resampling drift. The generated file is longer than the source.
    target_frames = max(n, int(LONG_TEST_SECONDS * fps))
    repeat_count = int(np.ceil(target_frames / n))
    long_source = (source * repeat_count)[:target_frames]
    long_rate = 1.0 + DRIFT_PPM / 1_000_000.0
    long_indices = np.minimum(
        (np.arange(target_frames) * long_rate).astype(int),
        target_frames - 1
    )
    long_frames = [long_source[i] for i in long_indices]
    save_case(22, "long_duration_test", long_frames, fps,
              "Extended Camera B recording with small cumulative clock-rate mismatch.",
              {"target_duration_seconds": target_frames / fps,
               "drift_ppm": DRIFT_PPM,
               "repeat_count": repeat_count,
               "note": "Synthetic long-duration sequence; frame resampling simulates drift."})

    # Write a single manifest and verify that exactly 22 MP4s exist.
    manifest = {
        "input_camera_b": str(INPUT_VIDEO),
        "camera_a_modified": False,
        "description": "22 edge-case MP4 videos generated exclusively from Camera B.",
        "scenario_count": len(CASES),
        "cases": CASES
    }
    (OUTPUT_DIR / "ground_truth.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    mp4_files = sorted(OUTPUT_DIR.glob("*.mp4"))
    print("\n----------------------------------------")
    print(f"Generation complete: {len(mp4_files)} MP4 videos")
    print(f"Output folder: {OUTPUT_DIR.resolve()}")
    print(f"Manifest: {(OUTPUT_DIR / 'ground_truth.json').resolve()}")
    if len(mp4_files) != 22:
        raise RuntimeError(f"Expected 22 MP4s, but found {len(mp4_files)}.")
    print("PASS: exactly 22 edge-case MP4 videos were generated.")
    print("----------------------------------------")


if __name__ == "__main__":
    main()
