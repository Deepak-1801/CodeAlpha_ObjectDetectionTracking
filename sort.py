import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

# Calculate Intersection over Union (IoU)
def iou_batch(boxes1, boxes2):

    boxes1 = np.expand_dims(boxes1, 1)
    boxes2 = np.expand_dims(boxes2, 0)

    xx1 = np.maximum(boxes1[..., 0], boxes2[..., 0])
    yy1 = np.maximum(boxes1[..., 1], boxes2[..., 1])
    xx2 = np.minimum(boxes1[..., 2], boxes2[..., 2])
    yy2 = np.minimum(boxes1[..., 3], boxes2[..., 3])

    width = np.maximum(0, xx2 - xx1)
    height = np.maximum(0, yy2 - yy1)

    intersection = width * height

    area1 = (
        (boxes1[..., 2] - boxes1[..., 0]) *
        (boxes1[..., 3] - boxes1[..., 1])
    )

    area2 = (
        (boxes2[..., 2] - boxes2[..., 0]) *
        (boxes2[..., 3] - boxes2[..., 1])
    )

    union = area1 + area2 - intersection

    return intersection / np.maximum(union, 1e-6)


# Convert bounding box to Kalman measurement

# Convert bounding box to Kalman measurement
def convert_bbox_to_z(bbox):

    bbox = np.asarray(bbox).reshape(-1)

    width = float(bbox[2] - bbox[0])
    height = float(bbox[3] - bbox[1])

    center_x = float(bbox[0] + width / 2)
    center_y = float(bbox[1] + height / 2)

    area = width * height
    aspect_ratio = width / max(height, 1e-6)

    return np.array([
        [center_x],
        [center_y],
        [area],
        [aspect_ratio]
    ], dtype=float)


# Convert Kalman state to bounding box
def convert_x_to_bbox(state):

    state = np.asarray(state).reshape(-1)

    center_x = float(state[0])
    center_y = float(state[1])
    area = float(state[2])
    aspect_ratio = float(state[3])

    width = np.sqrt(max(area * aspect_ratio, 0))
    height = area / max(width, 1e-6)

    return np.array([
        center_x - width / 2,
        center_y - height / 2,
        center_x + width / 2,
        center_y + height / 2
    ], dtype=float)


# Individual object tracker
class KalmanBoxTracker:

    count = 0

    def __init__(self, bbox):

        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])

        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])

        self.kf.R[2:, 2:] *= 10
        self.kf.P[4:, 4:] *= 1000
        self.kf.P *= 10
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = convert_bbox_to_z(bbox)

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count + 1
        KalmanBoxTracker.count += 1

        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def update(self, bbox):

        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

        self.kf.update(convert_bbox_to_z(bbox))

    def predict(self):

        self.kf.predict()

        self.age += 1

        if self.time_since_update > 0:
            self.hit_streak = 0

        self.time_since_update += 1

        return convert_x_to_bbox(self.kf.x)

    def get_state(self):

        return convert_x_to_bbox(self.kf.x)


# Match detections with existing trackers
def associate_detections_to_trackers(
    detections, trackers, iou_threshold=0.3
):

    if len(trackers) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(len(detections), dtype=int),
            np.empty((0,), dtype=int)
        )

    iou_matrix = iou_batch(detections, trackers)

    row_indices, col_indices = linear_sum_assignment(-iou_matrix)

    matches = []
    unmatched_detections = []
    unmatched_trackers = []

    for index in range(len(detections)):
        if index not in row_indices:
            unmatched_detections.append(index)

    for index in range(len(trackers)):
        if index not in col_indices:
            unmatched_trackers.append(index)

    for row, col in zip(row_indices, col_indices):

        if iou_matrix[row, col] < iou_threshold:
            unmatched_detections.append(row)
            unmatched_trackers.append(col)
        else:
            matches.append([row, col])

    return (
        np.array(matches, dtype=int).reshape(-1, 2),
        np.array(unmatched_detections, dtype=int),
        np.array(unmatched_trackers, dtype=int)
    )


# Main SORT tracking class
class Sort:

    def __init__(
        self,
        max_age=10,
        min_hits=2,
        iou_threshold=0.3
    ):

        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold

        self.trackers = []
        self.frame_count = 0

    def update(self, detections=np.empty((0, 5))):

        self.frame_count += 1

        detections = np.asarray(detections, dtype=float)

        if detections.size == 0:
            detections = np.empty((0, 5))

        detections = detections.reshape(-1, 5)

        predicted_boxes = []

        for tracker in self.trackers:

            prediction = tracker.predict()

            predicted_boxes.append(prediction)

        if len(predicted_boxes) > 0:
            predicted_boxes = np.array(predicted_boxes)
        else:
            predicted_boxes = np.empty((0, 4))

        matches, unmatched_detections, unmatched_trackers = (
            associate_detections_to_trackers(
                detections[:, :4],
                predicted_boxes,
                self.iou_threshold
            )
        )

        # Update matched trackers
        for detection_index, tracker_index in matches:

            self.trackers[tracker_index].update(
                detections[detection_index, :4]
            )

        # Create new trackers for unmatched detections
        for detection_index in unmatched_detections:

            tracker = KalmanBoxTracker(
                detections[detection_index, :4]
            )

            self.trackers.append(tracker)

        # Remove old trackers and collect active results
        results = []
        active_trackers = []

        for tracker in self.trackers:

            if tracker.time_since_update <= self.max_age:

                active_trackers.append(tracker)

                if (
                    tracker.time_since_update == 0
                    and (
                        tracker.hit_streak >= self.min_hits
                        or self.frame_count <= self.min_hits
                    )
                ):

                    bbox = tracker.get_state()

                    results.append([
                        bbox[0],
                        bbox[1],
                        bbox[2],
                        bbox[3],
                        tracker.id
                    ])

        self.trackers = active_trackers

        if len(results) > 0:
            return np.array(results)

        return np.empty((0, 5))
