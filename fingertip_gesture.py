import math
from collections import Counter, deque

import cv2
import numpy as np

MIN_GAP_DEPTH_RATIO = 0.3      # a gap between two fingers must be deeper than 0.3 * palm radius
FINGERTIP_REACH_RATIO = 1.5    # a hull point is a fingertip candidate if it is farther than 1.5 * palm radius
POINT_REACH_RATIO = 1.8        # no gaps but reach > 1.8 * palm radius -> one raised finger

GESTURES = {
    0: "stop",      # fist: stop drawing
    1: "draw",      # one finger: draw
    2: "stop",      # two fingers: stop drawing (pen up)
    3: "predict",   # three fingers: recognize the drawing
    4: "stop",      # four fingers: stop
    5: "clear",     # open palm: clear the canvas
}


def get_fingertip(mask, min_contour_area=3000):
    """mask: uint8 (H, W) with values 0 or 255 -> (x, y, gesture, fingers)

    Algorithm: Contours + Convex Hull + Convexity Defects + finger counting.
    Assumes the hand is raised upwards (wrist at the bottom), as with a normal webcam.
    """
    if mask is None or mask.size == 0:
        return None, None, "none", 0

    # 1) Contours: the largest external contour is the hand
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    large_contours = [contour for contour in contours if cv2.contourArea(contour) > min_contour_area]
    if not large_contours:
        return None, None, "none", 0
    hand_contour = max(large_contours, key=cv2.contourArea)

    # Filled image of the hand only (used for distance transform and hull - object)
    hand_only = np.zeros_like(mask)
    cv2.drawContours(hand_only, [hand_contour], -1, 255, cv2.FILLED)

    # 2) Palm center and radius: the biggest circle inside the hand (distance transform)
    distance_map = cv2.distanceTransform(hand_only, cv2.DIST_L2, 5)
    _, palm_radius, _, palm_center = cv2.minMaxLoc(distance_map)
    palm_x, palm_y = palm_center
    if palm_radius <= 5:
        return None, None, "none", 0

    # 3) Convex hull of the hand contour
    hull = cv2.convexHull(hand_contour)
    hull_points = hull[:, 0, :]

    # 4) Fingertip: the hull point farthest from the palm center
    #    Points below the palm (wrist / forearm) are ignored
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

    # 5) Convexity defects = convex difference (hull - object)
    #    Every concave region becomes its own connected component.
    #    A component is a gap between two fingers only if both hull points
    #    around it are fingertips (far from the palm) and it is deep enough.
    hull_mask = np.zeros_like(mask)
    cv2.drawContours(hull_mask, [hull], -1, 255, cv2.FILLED)
    convex_difference = cv2.subtract(hull_mask, hand_only)
    depth_map = cv2.distanceTransform(hull_mask, cv2.DIST_L2, 5)  # distance of each pixel from the hull border
    _, gap_labels = cv2.connectedComponents(convex_difference, connectivity=8)

    finger_gap_labels = set()
    for index in range(len(hull_points)):
        start_point = hull_points[index]
        end_point = hull_points[(index + 1) % len(hull_points)]

        # Both ends of this hull edge must be fingertips
        start_reach = math.hypot(start_point[0] - palm_x, start_point[1] - palm_y)
        end_reach = math.hypot(end_point[0] - palm_x, end_point[1] - palm_y)
        if min(start_reach, end_reach) < palm_radius * FINGERTIP_REACH_RATIO:
            continue
        if max(start_point[1], end_point[1]) > palm_y + palm_radius * 0.5:
            continue  # wrist / forearm points below the palm are not fingers

        # Probe a point inside the gap: the edge midpoint moved 4 px toward the palm center
        middle_x = (start_point[0] + end_point[0]) / 2.0
        middle_y = (start_point[1] + end_point[1]) / 2.0
        step = np.array([palm_x - middle_x, palm_y - middle_y])
        step = step / (np.linalg.norm(step) + 1e-6) * 4
        probe_x = int(round(middle_x + step[0]))
        probe_y = int(round(middle_y + step[1]))
        probe_x = min(max(probe_x, 0), mask.shape[1] - 1)
        probe_y = min(max(probe_y, 0), mask.shape[0] - 1)
        gap_label = gap_labels[probe_y, probe_x]
        if gap_label == 0 or gap_label in finger_gap_labels:
            continue

        # Keep the gap only if it is deep enough (removes 1-pixel slivers along the hull)
        if depth_map[gap_labels == gap_label].max() > palm_radius * MIN_GAP_DEPTH_RATIO:
            finger_gap_labels.add(gap_label)
    finger_gaps = len(finger_gap_labels)

    # 6) Finger counting
    if finger_gaps > 0:
        fingers = min(finger_gaps + 1, 5)   # n gaps between fingers -> n + 1 fingers
    elif farthest_distance > palm_radius * POINT_REACH_RATIO:
        fingers = 1                          # no gaps but something sticks out -> one finger
    else:
        fingers = 0                          # compact shape -> fist

    gesture = GESTURES.get(fingers, "stop")
    return fingertip[0], fingertip[1], gesture, fingers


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
            gesture_history.append(raw_gesture)
            smooth_gesture = Counter(gesture_history).most_common(1)[0][0]
        else:
            gesture_history.clear()
            smooth_gesture = "none"

        if x is not None and y is not None:
            cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)

        label = f"{smooth_gesture} (fingers: {fingers})" if raw_gesture != "none" else "none"
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow("B = background, C = clear bg, Q = quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("b"):
            set_background(frame)
            print("background saved")
        elif key == ord("c"):
            set_background(None)
            print("background cleared")
        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()
