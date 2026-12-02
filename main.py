
import cv2
import numpy as np
import os
from ultralytics import YOLO
from sort import Sort

# Create output directory
os.makedirs("outputs", exist_ok=True)

# Load YOLO model
print("Loading YOLO model...")
model = YOLO("yolov8n.pt")

# Initialize SORT
tracker = Sort(max_age=50, min_hits=2, iou_threshold=0.2)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access webcam!")
    exit()

# Video recording settings
video_writer = None
output_path = "outputs/tracked_output.mp4"
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

print("YOLO + SORT tracking started!")
print("Output will be saved to:", output_path)
print("Press Q to stop.")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Unable to read webcam frame")
        break

    # Initialize video writer using actual frame dimensions
    if video_writer is None:
        height, width = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 20.0

        video_writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height)
        )

        if not video_writer.isOpened():
            print("Error: Cannot create output video!")
            break

    # YOLO detection
    results = model.predict(
        source=frame,
        conf=0.5,
        verbose=False
    )

    detections = []

    # Extract detected bounding boxes
    for result in results:
        for box in result.boxes:

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = float(box.conf[0].cpu())

            detections.append([
                x1, y1, x2, y2, confidence
            ])

    if detections:
        detections = np.array(detections, dtype=float)
    else:
        detections = np.empty((0, 5))

    # SORT tracking
    tracked_objects = tracker.update(detections)

    # Draw tracking results
    for tracked in tracked_objects:

        x1, y1, x2, y2, track_id = tracked

        x1, y1, x2, y2 = map(
            int, [x1, y1, x2, y2]
        )

        matching_class = "Object"
        best_iou = 0

        # Match tracked box with YOLO detection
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

        # Display object name and ID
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

    # Display recording status
    cv2.putText(
        frame,
        "RECORDING",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    # Save processed frame
    video_writer.write(frame)

    # Display webcam output
    cv2.imshow(
        "CodeAlpha - YOLO + SORT Tracking",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()

if video_writer is not None:
    video_writer.release()

cv2.destroyAllWindows()

print("Tracking stopped!")
print("Output video saved at:", output_path)
