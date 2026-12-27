"""AirScribe - نسخة تشغيل نظيفة (Role 1)."""
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np
import streamlit as st

import hand_segmentation
from air_drawing_features import PALETTE, OneEuroFilter, draw_stroke, open_camera
from data_prep import projection_features
from hand_segmentation import get_hand_mask, set_background
from role4_drawing_engine import prepare_image
from role5_feature_extraction import skeletonize_image
from role6_model_training import build_vector, extract_groups
from fingertip_gesture import get_fingertip

ROI_START = 0.35
SCALE = 0.5
COLOR = PALETTE[0][1]

CLEAR_HOLD = 4
PREDICT_HOLD = 2
PEN_GRACE = 10
MAX_JUMP = 70.0
JUMP_HOLD = 3


def hand_area(frame):
    roi = frame[:, int(frame.shape[1] * ROI_START):]
    return cv2.resize(roi, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


@st.cache_resource
def load_bundle():
    return joblib.load("results/model.pkl")


def recognize(image28, kind):
    bundle = load_bundle()
    vector = build_vector(extract_groups(image28), bundle["groups"]).reshape(1, -1)
    probabilities = bundle["model"].predict_proba(vector)[0]
    labels = bundle["label_encoder"].inverse_transform(np.arange(len(probabilities)))
    allowed = np.array([str(c).isdigit() == (kind == "Digits") for c in labels])
    probabilities = np.where(allowed, probabilities, 0)
    best = int(np.argmax(probabilities))
    total = probabilities.sum()
    return str(labels[best]), float(probabilities[best] / total) if total > 0 else 0.0


def detect_hand_and_fingers(mask, min_area=900):
    """عد صوابع مباشر ومستقر من الماسك (بديل للعتبات الضيقة)."""
    if mask is None or mask.size == 0:
        return None, None, "none", 0

    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
    clean = cv2.dilate(clean, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not valid:
        return None, None, "none", 0

    hand = max(valid, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(hand)
    if w < 20 or h < 20:
        return None, None, "none", 0

    hull = cv2.convexHull(hand)
    top_pts = hull[:, 0, :]
    tip = min(top_pts, key=lambda pt: pt[1])
    tip_x, tip_y = int(tip[0]), int(tip[1])

    hull_idx = cv2.convexHull(hand, returnPoints=False)
    defects = None
    if hull_idx is not None and len(hull_idx) > 3:
        try:
            defects = cv2.convexityDefects(hand, hull_idx)
        except cv2.error:
            defects = None

    dist = cv2.distanceTransform(
        cv2.drawContours(np.zeros_like(clean), [hand], -1, 255, cv2.FILLED),
        cv2.DIST_L2,
        5,
    )
    _, radius, _, center = cv2.minMaxLoc(dist)
    cx, cy = center

    gap_count = 0
    if defects is not None and radius > 8:
        for i in range(defects.shape[0]):
            s, e, f, depth = defects[i, 0]
            depth_px = depth / 256.0
            start = tuple(hand[s][0])
            end = tuple(hand[e][0])
            far = tuple(hand[f][0])

            a = np.hypot(end[0] - start[0], end[1] - start[1])
            b = np.hypot(far[0] - start[0], far[1] - start[1])
            c = np.hypot(end[0] - far[0], end[1] - far[1])
            if b * c == 0:
                continue
            cos_angle = np.clip((b * b + c * c - a * a) / (2 * b * c), -1.0, 1.0)
            angle_deg = np.degrees(np.arccos(cos_angle))

            if depth_px > radius * 0.45 and angle_deg < 92 and far[1] <= cy + radius * 1.1:
                gap_count += 1

    if gap_count == 0:
        aspect = h / max(w, 1)
        reach = np.hypot(tip_x - cx, tip_y - cy)
        if reach > radius * 1.35 or aspect > 1.25:
            fingers = 1
        else:
            fingers = 0
    else:
        fingers = min(5, gap_count + 1)

    gesture_map = {
        0: "stop",
        1: "draw",
        2: "stop",
        3: "predict",
        4: "clear",
        5: "clear",
    }
    return tip_x, tip_y, gesture_map.get(fingers, "stop"), fingers


def init_state(state):
    state.history = deque(maxlen=5)
    state.canvas = state.glow_layer = state.smooth = state.last_point = None
    state.filter = OneEuroFilter()
    state.image28 = state.skeleton = state.projection = None
    state.last_gesture, state.result = "none", ""
    state.streak = state.gap = state.jumps = 0
    state.predicted_lock = False
    state.kind = "Letters"
    state.camera_on = False


def clear_drawing(state):
    if state.canvas is not None:
        state.canvas[:] = 0
    if state.glow_layer is not None:
        state.glow_layer[:] = 0
    state.last_point = state.image28 = state.skeleton = state.projection = None
    state.filter.reset()
    state.result = ""
    state.predicted_lock = False


def run_prediction(state):
    if state.canvas is None:
        return
    image28 = prepare_image(state.canvas)
    if not image28.any():
        state.result = "Draw something first"
        return
    state.image28 = image28
    state.skeleton = skeletonize_image(image28)
    state.projection = projection_features(image28)
    try:
        label, confidence = recognize(image28, state.kind)
        state.result = f"{label}  ({confidence:.0%})"
    except Exception as exc:
        state.result = f"Error: {exc}"


def switch_kind(state, new_kind):
    if state.kind != new_kind:
        state.kind = new_kind
        state.result = ""
    state.camera_on = False


def process_frame(frame, state, thickness):
    frame = cv2.flip(frame, 1)
    left = int(frame.shape[1] * ROI_START)
    roi = frame[:, left:]

    mask = get_hand_mask(hand_area(frame))
    x, y, raw_gesture, fingers = get_fingertip(mask, min_contour_area=int(3000 * SCALE**2))

    if raw_gesture != "none":
        state.history.append((raw_gesture, fingers))
        (gesture, smooth_fingers), _ = Counter(state.history).most_common(1)[0]
    else:
        state.history.clear()
        gesture, smooth_fingers = "none", 0

    if state.canvas is None or state.canvas.shape != roi.shape:
        state.canvas = np.zeros(roi.shape, np.uint8)
        state.glow_layer = np.zeros(roi.shape, np.uint8)

    state.streak = state.streak + 1 if gesture == state.last_gesture else 1

    point = None
    if x is not None and y is not None:
        sx, sy = x / SCALE, y / SCALE
        far = state.smooth is not None and np.hypot(sx - state.smooth[0], sy - state.smooth[1]) > MAX_JUMP
        state.jumps = state.jumps + 1 if far else 0
        if not far or state.jumps >= JUMP_HOLD:
            if state.smooth is not None and far:
                state.filter.reset()
                state.last_point = None
            fx, fy = state.filter((sx, sy))
            state.smooth = (float(fx), float(fy))
            state.jumps = 0
        point = (int(round(state.smooth[0])), int(round(state.smooth[1])))

    if gesture == "draw" and point is not None:
        state.predicted_lock = False
        start_pt = state.last_point or point
        pts = np.array([start_pt, point], dtype=np.int32)
        draw_stroke(state.canvas, state.glow_layer, pts, COLOR, thickness, "Normal")
        state.last_point = point
        state.gap = 0
    else:
        state.gap += 1
        if state.gap >= PEN_GRACE:
            state.last_point = None
            if point is None:
                state.smooth = None
                state.filter.reset()

    if gesture == "clear" and state.streak >= CLEAR_HOLD:
        clear_drawing(state)
        state.streak = 0
    elif gesture == "predict" and state.streak >= PREDICT_HOLD and not state.predicted_lock:
        run_prediction(state)
        state.predicted_lock = True
    elif gesture in {"draw", "none"}:
        state.predicted_lock = False

    state.last_gesture = gesture

    roi[:] = cv2.addWeighted(roi, 0.78, state.canvas, 0.95, 0.0)
    if point is not None:
        cv2.circle(roi, point, 8, COLOR, -1)
        cv2.circle(roi, point, 12, (255, 255, 255), 1)
    cv2.rectangle(frame, (left, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 255, 0), 2)
    return frame, mask, gesture, smooth_fingers, raw_gesture


def main():
    st.set_page_config(page_title="AirScribe", layout="wide")
    st.title("AirScribe ✍️")
    state = st.session_state
    if "history" not in state:
        init_state(state)

    thickness = st.sidebar.slider("Brush size", 8, 30, 20)

    col_letters, col_digits = st.columns(2)
    letters_active = state.kind == "Letters"
    digits_active = state.kind == "Digits"
    if col_letters.button(
        "🔤 Letters" + (" (active)" if letters_active else ""),
        use_container_width=True,
        type="primary" if letters_active else "secondary",
    ):
        switch_kind(state, "Letters")
        st.rerun()

    if col_digits.button(
        "🔢 Digits" + (" (active)" if digits_active else ""),
        use_container_width=True,
        type="primary" if digits_active else "secondary",
    ):
        switch_kind(state, "Digits")
        st.rerun()

    run = st.toggle("Start camera", value=state.camera_on, key="camera_toggle")
    state.camera_on = run

    col_bg, col_pred, col_clr = st.columns(3)
    save_background = col_bg.button("Save background (hand out of green box)")
    manual_predict = col_pred.button("Predict now")
    manual_clear = col_clr.button("Clear canvas")

    if manual_clear:
        clear_drawing(state)
    if manual_predict:
        run_prediction(state)

    st.caption("1 finger = draw · 2 = stop · 3 = predict · 4/5 (open palm) = clear")

    video_column, side_column = st.columns([3, 1])
    video_box = video_column.empty()
    side_column.caption("Hand mask (Segmentation)")
    mask_box, text_box = side_column.empty(), side_column.empty()

    st.subheader("Pipeline: from drawing to prediction")
    first, second, third = st.columns(3)
    first.caption("28x28 image (Drawing engine)")
    image_box = first.empty()
    second.caption("Skeleton (Feature extraction)")
    skeleton_box = second.empty()
    third.caption("Projection profiles (Data)")
    projection_box = third.empty()

    def show_pipeline():
        if state.image28 is None:
            image_box.empty()
            skeleton_box.empty()
            projection_box.empty()
            return
        image_box.image(state.image28, width=170)
        skeleton_box.image(cv2.resize(state.skeleton, (170, 170), interpolation=cv2.INTER_NEAREST))
        projection_box.line_chart(
            {"rows": state.projection[:28], "columns": state.projection[28:]},
            height=170,
        )

    show_pipeline()
    if not run:
        return

    camera = open_camera()
    if camera is None:
        st.error("Camera did not open. Close any other program using it.")
        return

    needs_background = save_background or getattr(hand_segmentation, "_background", None) is None
    capture_at = time.time() + 3 if needs_background else None
    frame_count, last_time, fps, shown_result, failed_reads = 0, time.time(), 0.0, None, 0

    try:
        while True:
            is_read, frame = camera.read()
            if not is_read or frame is None:
                failed_reads += 1
                time.sleep(0.02)
                if failed_reads >= 25:
                    st.error("Could not read from the camera.")
                    break
                continue
            failed_reads = 0

            if capture_at is not None and time.time() >= capture_at:
                set_background(hand_area(cv2.flip(frame, 1)))
                capture_at = None

            shown, mask, gesture, fingers, raw_gesture = process_frame(frame, state, thickness)
            mask_px = int(cv2.countNonZero(mask)) if mask is not None and mask.size > 0 else 0

            if capture_at is not None:
                cv2.putText(
                    shown,
                    f"Background in {int(capture_at - time.time()) + 1}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
            last_time = now

            display_frame = cv2.resize(shown, (640, 360)) if shown.shape[1] > 640 else shown
            video_box.image(display_frame, channels="BGR", output_format="JPEG")

            if frame_count % 3 == 0:
                if mask is not None and mask.size > 0:
                    mask_box.image(mask, clamp=True)
                text_box.markdown(
                    f"### {state.result or 'No prediction yet'}\n\n"
                    f"**Gesture:** `{gesture}` ({fingers}f · raw `{raw_gesture}`) · streak `{state.streak}`\n\n"
                    f"**Mask px:** `{mask_px}` · **FPS:** `{fps:.0f}`"
                )

            if state.result != shown_result:
                show_pipeline()
                shown_result = state.result

            frame_count += 1
            time.sleep(0.01)
    finally:
        camera.release()


if __name__ == "__main__":
    main()
