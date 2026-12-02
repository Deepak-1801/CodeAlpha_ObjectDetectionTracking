
import numpy as np
from sort import Sort

# Create SORT tracker
tracker = Sort()

# Simulated detections:
# [x1, y1, x2, y2, confidence]

detections = np.array([
    [100, 100, 200, 250, 0.95],
    [300, 100, 400, 250, 0.90]
])

# First frame
results = tracker.update(detections)

print("Frame 1:")
print(results)

# Second frame: objects move slightly
detections = np.array([
    [110, 105, 210, 255, 0.96],
    [310, 105, 410, 255, 0.91]
])

results = tracker.update(detections)

print("\nFrame 2:")
print(results)

print("\nSORT tracking test completed!")
