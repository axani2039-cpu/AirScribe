import math
from collections import Counter, deque

import cv2
import numpy as np

MIN_GAP_DEPTH_RATIO = 0.3
FINGERTIP_REACH_RATIO = 1.5
POINT_REACH_RATIO = 1.8

GESTURES = {
    0: "stop",
    1: "draw",
    2: "stop",
    3: "predict",
    4: "stop",
    5: "clear",
}


def get_fingertip(mask, min_contour_area=3000):
    if mask is None or mask.size == 0:
        return None, None, "none", 0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    large_contours = [contour for contour in contours if cv2.contourArea(contour) > min_contour_area]
    if not large_contours:
        return None, None, "none", 0
    hand_contour = max(large_contours, key=cv2.contourArea)

    hand_only = np.zeros_like(mask)
    cv2.drawContours(hand_only, [hand_contour], -1, 255, cv2.FILLED)

    distance_map = cv2.distanceTransform(hand_only, cv2.DIST_L2, 5)
    _, palm_radius, _, palm_center = cv2.minMaxLoc(distance_map)
    palm_x, palm_y = palm_center
    if palm_radius <= 5:
        return None, None, "none", 0

    hull = cv2.convexHull(hand_contour)
    hull_points = hull[:, 0, :]

    fingertip = None
    farthest_distance = -1.0
    for point_x, point_y in hull_points:
        if point_y > palm_y + palm_radius * 0.5:
            continue
        distance = math.hypot(point_x - palm_x, point_y - palm_y)
        if distance > farthest_distance:
            farthest_distance = distance
            fingertip = (int(point_x), int(point_y))
    if fingertip is None:
        return None, None, "none", 0

    hull_mask = np.zeros_like(mask)
    cv2.drawContours(hull_mask, [hull], -1, 255, cv2.FILLED)
    convex_difference = cv2.subtract(hull_mask, hand_only)
    outside_hull = cv2.bitwise_not(hull_mask)
    depth_map = cv2.distanceTransform(outside_hull, cv2.DIST_L2, 5)
    _, gap_labels = cv2.connectedComponents(convex_difference, connectivity=8)

    height, width = mask.shape
    probe_step = max(4.0, palm_radius * 0.15)
    finger_gap_labels = set()
    for index in range(len(hull_points)):
        start_point = hull_points[index]
        end_point = hull_points[(index + 1) % len(hull_points)]

        start_reach = math.hypot(start_point[0] - palm_x, start_point[1] - palm_y)
        end_reach = math.hypot(end_point[0] - palm_x, end_point[1] - palm_y)
        if min(start_reach, end_reach) < palm_radius * FINGERTIP_REACH_RATIO:
            continue

        mid_point = (start_point + end_point) * 0.5
        step = np.array([palm_x - mid_point[0], palm_y - mid_point[1]], dtype=np.float32)
        step = step / (np.linalg.norm(step) + 1e-6) * probe_step
        probe_x = int(np.clip(round(mid_point[0] + step[0]), 0, width - 1))
        probe_y = int(np.clip(round(mid_point[1] + step[1]), 0, height - 1))
        label = int(gap_labels[probe_y, probe_x])
        if label == 0:
            continue

        if np.max(depth_map[gap_labels == label]) > palm_radius * MIN_GAP_DEPTH_RATIO:
            finger_gap_labels.add(label)

    if finger_gap_labels:
        fingers = min(5, len(finger_gap_labels) + 1)
    elif farthest_distance > palm_radius * POINT_REACH_RATIO:
        fingers = 1
    else:
        fingers = 0

    return fingertip[0], fingertip[1], GESTURES.get(fingers, "stop"), fingers


if __name__ == "__main__":
    from hand_segmentation import get_hand_mask, set_background

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("الكاميرا مش بتفتح، جرب VideoCapture(1)")

    gesture_history = deque(maxlen=5)
    while True:
        is_read, frame = camera.read()
        if not is_read:
            break
        frame = cv2.flip(frame, 1)

        mask = get_hand_mask(frame)
        x, y, raw_gesture, fingers = get_fingertip(mask)
        if raw_gesture != "none":
            gesture_history.append((raw_gesture, fingers))
            smooth_gesture, smooth_fingers = Counter(gesture_history).most_common(1)[0][0]
        else:
            gesture_history.clear()
            smooth_gesture, smooth_fingers = "none", 0

        if x is not None and y is not None:
            cv2.circle(frame, (x, y), 8, (0, 255, 255), -1)
        cv2.putText(
            frame,
            f"{smooth_gesture} ({smooth_fingers}f)",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )
        cv2.imshow(
            "B = background, C = clear bg, Q = quit",
            np.hstack([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]),
        )

        key = cv2.waitKey(1) & 0xFF
        if key == ord("b"):
            set_background(frame)
        elif key == ord("c"):
            set_background(None)
        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()