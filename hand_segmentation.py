import os
import time

import cv2
import numpy as np
from scipy import ndimage

_background = None  # الخلفية (float32)، بتتحدّث تدريجياً بعد ما تتحفظ بـ set_background
BACKGROUND_UPDATE_RATE = 0.05  # سرعة تأقلم الخلفية مع تغيّر الإضاءة


def set_background(frame):
    """ابعتلها frame فيه الخلفية بس (من غير إيد). لو None يبقى color فقط."""
    global _background
    _background = None if frame is None else cv2.GaussianBlur(frame, (5, 5), 0).astype(np.float32)


def get_hand_mask(frame):
    """frame: صورة BGR (H, W, 3)  ->  mask: uint8 (H, W) قيمه 0 أو 255"""
    blurred_frame = cv2.GaussianBlur(frame, (5, 5), 0)

    # 1) لون البشرة: YCrCb AND HSV
    ycrcb_frame = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2YCrCb)
    hsv_frame = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2HSV)
    ycrcb_mask = cv2.inRange(ycrcb_frame, (0, 133, 77), (255, 173, 135))
    hsv_low_mask = cv2.inRange(hsv_frame, (0, 25, 50), (20, 150, 255))
    hsv_high_mask = cv2.inRange(hsv_frame, (160, 25, 50), (180, 150, 255))
    skin_mask = cv2.bitwise_and(ycrcb_mask, cv2.bitwise_or(hsv_low_mask, hsv_high_mask))

    # 2) Background subtraction: نقبل بس اللي اتغيّر عن الخلفية
    if _background is not None and _background.shape == blurred_frame.shape:
        difference = cv2.absdiff(blurred_frame, _background.astype(np.uint8))
        moving_mask = cv2.inRange(cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY), 25, 255)
        skin_mask = cv2.bitwise_and(skin_mask, moving_mask)

    # 3) Morphology
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
    closed_mask = cv2.morphologyEx(opened_mask, cv2.MORPH_CLOSE, kernel)

    # 4) أكبر Connected Component
    component_count, component_labels, component_stats, _ = cv2.connectedComponentsWithStats(closed_mask, connectivity=8)
    if component_count <= 1:
        return np.zeros_like(closed_mask)
    largest_label = 1 + np.argmax(component_stats[1:, cv2.CC_STAT_AREA])
    hand_mask = np.where(component_labels == largest_label, 255, 0).astype(np.uint8)

    # 5) Hole filling
    hand_mask = (ndimage.binary_fill_holes(hand_mask > 0) * 255).astype(np.uint8)

    # 6) نحدّث الخلفية بس برّه منطقة الإيد (موسّعة شوية) عشان تتأقلم مع الإضاءة
    if _background is not None and _background.shape == blurred_frame.shape:
        safe_area = cv2.dilate(hand_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) == 0
        _background[safe_area] += BACKGROUND_UPDATE_RATE * (blurred_frame[safe_area].astype(np.float32) - _background[safe_area])
    return hand_mask


if __name__ == "__main__":
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("الكاميرا مش بتفتح، جرب VideoCapture(1)")

    while True:
        is_read, frame = camera.read()
        if not is_read:
            break
        frame = cv2.flip(frame, 1)

        hand_mask = get_hand_mask(frame)
        mask_bgr = cv2.cvtColor(hand_mask, cv2.COLOR_GRAY2BGR)
        shown = np.hstack([frame, mask_bgr])
        cv2.imshow("B = background, C = clear bg, S = save, Q = quit", shown)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("b"):
            set_background(frame)
            print("background saved")
        elif key == ord("c"):
            set_background(None)
            print("background cleared")
        elif key == ord("s"):
            save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"sample_{int(time.time())}.png")
            cv2.imwrite(save_path, shown)
            print("saved to:", save_path)
        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()
