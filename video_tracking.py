
import cv2
import numpy as np
import os
from ultralytics import YOLO
from sort import Sort

# Input and output video paths
input_video = "videos/sample_video.mp4"
output_video = "outputs/video_tracking_output.mp4"

# Create output directory
os.makedirs("outputs", exist_ok=True)

# Load YOLO model
print("Loading YOLO model...")
model = YOLO("yolov8n.pt")

# Initialize SORT tracker
tracker = Sort(
    max_age=10,
    min_hits=2,
    iou_threshold=0.3
)

# Open input video
cap = cv2.VideoCapture(input_video)

if not cap.isOpened():
    print("Error: Cannot open input video!")
    print("Check the path:", input_video)
    exit()

# Read video properties
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 20.0

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("Video opened successfully!")
print("Resolution:", width, "x", height)
print("FPS:", fps)
print("Total frames:", total_frames)

# Create output video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    output_video,
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    print("Error: Cannot create output video!")
    cap.release()
    exit()

frame_number = 0

print("Starting object detection and tracking...")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    # YOLO object detection
    results = model.predict(
        source=frame,
        conf=0.5,
        verbose=False
    )

    detections = []

    # Extract bounding boxes and confidence
    for result in results:

        for box in result.boxes:

            x1, y1, x2, y2 = (
                box.xyxy[0].cpu().numpy()
            )

            confidence = float(box.conf[0].cpu())

            detections.append([
                x1, y1, x2, y2, confidence
            ])

    # Prepare detections for SORT
    if len(detections) > 0:
        detections = np.array(
            detections,
            dtype=float
        )
    else:
        detections = np.empty((0, 5))

    # SORT object tracking
    tracked_objects = tracker.update(detections)

    # Draw tracked objects
    for tracked in tracked_objects:

        x1, y1, x2, y2, track_id = tracked

        x1, y1, x2, y2 = map(
            int, [x1, y1, x2, y2]
        )

        matching_class = "Object"
        best_iou = 0

        # Match tracker box with YOLO detection
        for result in results:

            for box in result.boxes:

                bx1, by1, bx2, by2 = (
                    box.xyxy[0].cpu().numpy()
                )

                xx1 = max(x1, bx1)
                yy1 = max(y1, by1)
                xx2 = min(x2, bx2)
                yy2 = min(y2, by2)

                intersection = (
                    max(0, xx2 - xx1) *
                    max(0, yy2 - yy1)
                )

                area1 = max(0, x2 - x1) * max(0, y2 - y1)
                area2 = max(0, bx2 - bx1) * max(0, by2 - by1)

                union = area1 + area2 - intersection

                iou = intersection / max(union, 1e-6)

                if iou > best_iou:

                    best_iou = iou

                    class_id = int(box.cls[0].cpu())
                    matching_class = model.names[class_id]

        # Draw bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Display object name and tracking ID
        label = f"{matching_class} - ID: {int(track_id)}"

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Display frame progress
    cv2.putText(
        frame,
        f"Frame: {frame_number}/{total_frames}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    # Save processed frame
    writer.write(frame)

    # Display processed video
    cv2.imshow(
        "CodeAlpha - Video Object Tracking",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Processing stopped by user.")
        break

# Release resources
cap.release()
writer.release()
cv2.destroyAllWindows()

print("Video processing completed!")
print("Output saved at:", output_video)
