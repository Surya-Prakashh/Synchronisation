
import cv2

INPUT_VIDEO = "dataset.mp4"
OUTPUT_VIDEO = "flipped_video.mp4"

cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    raise Exception("Cannot open video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Horizontal flip
    flipped = cv2.flip(frame, 1)

    out.write(flipped)

cap.release()
out.release()
cv2.destroyAllWindows()

print("Video flipping completed!")
print("Saved:", OUTPUT_VIDEO)
