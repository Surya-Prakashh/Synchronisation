#!/usr/bin/env bash
# Build "Camera B" (perspective warp + brightness change) and an A|B split video.
# Usage: ./make_camera_b.sh   (reads dataset.mp4 from the current folder)
# Requires: ffmpeg (with libx264 and drawtext)
set -euo pipefail

IN="dataset.mp4"
OUT="."
mkdir -p "$OUT"

# --- Perspective warp (sense=source) -----------------------------------------
# Each pair is the point in the INPUT frame that gets stretched to a corner of
# the OUTPUT frame. All points stay inside the frame, so there are no black edges.
# Frame is 832x464. Move the points further from the corners = stronger angle.
#   x0,y0 -> output top-left      x1,y1 -> output top-right
#   x2,y2 -> output bottom-left   x3,y3 -> output bottom-right
X0=170; Y0=0
X1=832; Y1=110
X2=0;   Y2=464
X3=800; Y3=420

# --- Brightness / colour ------------------------------------------------------
BRIGHT=0.10     # -1.0 .. 1.0  (positive = brighter, negative = darker)
CONTRAST=1.06
SAT=1.05

WARP="perspective=x0=$X0:y0=$Y0:x1=$X1:y1=$Y1:x2=$X2:y2=$Y2:x3=$X3:y3=$Y3:sense=source:interpolation=cubic"
COLOR="eq=brightness=$BRIGHT:contrast=$CONTRAST:saturation=$SAT"

# Camera B (no audio, original frame timing kept)
ffmpeg -v error -y -i "$IN" -an \
  -vf "$WARP,$COLOR" \
  -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p \
  -fps_mode passthrough -movflags +faststart "$OUT/camera_b.mp4"

# Side-by-side split: A (original) | B
FPS=$(ffprobe -v error -select_streams v -show_entries stream=avg_frame_rate -of csv=p=0 "$IN")
LABEL="fontsize=22:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=6:x=12:y=h-34"
ffmpeg -v error -y -i "$IN" -i "$OUT/camera_b.mp4" -filter_complex \
  "[0:v]drawtext=text='Camera A (original)':$LABEL[a];\
[1:v]drawtext=text='Camera B (warp + brightness)':$LABEL[b];\
[a][b]hstack=inputs=2,fps=$FPS[v]" \
  -map "[v]" -an -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p \
  -movflags +faststart "$OUT/split_A_B.mp4"

echo "Done: $OUT/camera_b.mp4  $OUT/split_A_B.mp4"
