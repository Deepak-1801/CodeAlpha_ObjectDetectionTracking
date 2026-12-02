
# CodeAlpha Object Detection and Tracking

## Project Overview

This project implements a real-time object detection and tracking system using YOLOv8, OpenCV, and the SORT tracking algorithm.

The system detects objects in webcam streams and prerecorded videos, draws bounding boxes around detected objects, and assigns tracking IDs to follow objects across video frames.

## Technologies Used

- Python
- OpenCV
- YOLOv8
- Ultralytics
- SORT (Simple Online and Realtime Tracking)
- NumPy
- SciPy
- FilterPy

## Features

- Real-time webcam object detection
- Prerecorded video processing
- Object detection using pretrained YOLOv8
- Bounding box visualization
- Object tracking using SORT
- Tracking ID assignment
- Processed video output

## Project Structure

```text
CodeAlpha_ObjectDetectionTracking/
│
├── main.py
├── video_tracking.py
├── sort.py
├── test_sort.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── videos/
├── outputs/
└── yolov8n.pt
```

Note: The videos, output files, model weights, and virtual environment are excluded from GitHub.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/CodeAlpha_ObjectDetectionTracking.git
```

### 2. Open the project folder

```bash
cd CodeAlpha_ObjectDetectionTracking
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## How to Run

### Webcam Detection and Tracking

```bash
python main.py
```

### Video File Detection and Tracking

Place your input video inside the `videos` folder and configure its filename in `video_tracking.py`.

Run:

```bash
python video_tracking.py
```

The processed video will be saved in the `outputs` folder.

## Tracking Algorithm

The SORT algorithm uses object detections and Kalman filtering to estimate object positions across consecutive frames. It associates detections with existing tracks using Intersection over Union (IoU).

## Testing

The project was tested using:

- Webcam input
- Prerecorded video input
- Multiple object detections
- Tracking ID visualization
- SORT tracking simulation

## Future Improvements

- Improve tracking consistency during occlusion.
- Integrate Deep SORT for appearance-based tracking.
- Improve object-class association.
- Add object counting and analytics.
- Develop a graphical user interface.

## Author

CodeAlpha AI Internship Project

## Acknowledgement

Developed as part of the CodeAlpha Artificial Intelligence Internship.
