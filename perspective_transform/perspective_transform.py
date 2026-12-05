
import cv2
import numpy as np
import os

# -------------------------------
# CONFIGURATION
# -------------------------------

INPUT_VIDEO = "dataset.mp4"
OUTPUT_VIDEO = "perspective_transformed.mp4"

# -------------------------------
# OPEN VIDEO
# -------------------------------

cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    raise Exception("Cannot open input video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# -------------------------------
# DEFINE SOURCE POINTS
# -------------------------------
# Select four corners of the tennis court
# in the original video.

src_points = np.float32([
    [100, 100],       # Top-left
    [700, 100],       # Top-right
    [750, 400],       # Bottom-right
    [50, 400]         # Bottom-left
])

# -------------------------------
# DEFINE DESTINATION POINTS
# -------------------------------
# Change these coordinates to create
# the desired perspective.

dst_points = np.float32([
    [180, 50],
    [650, 50],
    [width - 20, height - 20],
    [20, height - 20]
])

# -------------------------------
# CALCULATE HOMOGRAPHY
# -------------------------------

H, status = cv2.findHomography(
    src_points,
    dst_points,
    method=0
)

if H is None:
    raise Exception("Homography calculation failed")

print("Homography Matrix:")
print(H)

# -------------------------------
# VIDEO WRITER
# -------------------------------

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

# -------------------------------
# TRANSFORM EACH FRAME
# -------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        break

    transformed = cv2.warpPerspective(
        frame,
        H,
        (width, height)
    )

    out.write(transformed)

    cv2.imshow("Original", frame)
    cv2.imshow("Transformed Perspective", transformed)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# RELEASE RESOURCES
# -------------------------------

cap.release()
out.release()
cv2.destroyAllWindows()

print("Perspective transformation completed!")
print("Output:", OUTPUT_VIDEO)
