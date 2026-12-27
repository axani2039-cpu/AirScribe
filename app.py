"""AirScribe - الواجهة اللي بتجمع شغل التيم كله (Role 1)."""
import json
import os
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np
import streamlit as st

import fingertip_gesture
import hand_segmentation
from data_prep import projection_features                      # عضو 1
from hand_segmentation import get_hand_mask, set_background    # عضو 2
from fingertip_gesture import get_fingertip                    # عضو 3
from air_drawing_features import PALETTE, OneEuroFilter, draw_stroke  # عضو 4
from role4_drawing_engine import prepare_image                 # تجهيز الـ 28x28
from role5_feature_extraction import skeletonize_image         # عضو 5
from role6_model_training import build_vector, extract_groups  # عضو 6

ROI_START = 0.35
SCALE = 0.5

if os.path.exists("gesture_settings.json"):
    with open("gesture_settings.json") as settings:
        for key, value in json.load(settings).items():
            setattr(fingertip_gesture, key, value)

COLOR = PALETTE[0][1]
CLEAR_HOLD = 15
PREDICT_HOLD = 6
PEN_GRACE = 12
MAX_JUMP = 60
JUMP_HOLD = 3


def hand_area(frame):
    roi = frame[:, int(frame.shape[1] * ROI_START):]
    return cv2.resize(roi, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


@st.cache_resource
def load_bundle():
    return joblib.load("results/model.pkl")


def recognize(image28, kind):
    """بنختار من الحروف بس أو الأرقام بس."""
    bundle = load_bundle()
    vector = build_vector(extract_groups(image28), bundle["groups"]).reshape(1, -1)
    probabilities = bundle["model"].predict_proba(vector)[0]
    labels = bundle["label_encoder"].inverse_transform(np.arange(len(probabilities)))
    allowed = np.array([str(c).isdigit() == (kind == "Digits") for c in labels])
    probabilities = np.where(allowed, probabilities, 0)
    best = int(np.argmax(probabilities))
    total = probabilities.sum()
    return str(labels[best]), float(probabilities[best] / total) if total > 0 else 0.0


def init_state(state):
    state.history = deque(maxlen=4)
    state.canvas = state.glow_layer = state.smooth = state.last_point = None
    state.filter = OneEuroFilter()
    state.image28 = state.skeleton = state.projection = None
    state.last_gesture, state.result = "none", ""
    state.streak = state.gap = state.jumps = 0
    state.kind = "Letters"


def clear_drawing(state):
    state.canvas[:] = 0
    if state.glow_layer is not None:
        state.glow_layer[:] = 0
    state.last_point = state.image28 = state.skeleton = state.projection = None
    state.filter.reset()
    state.result = ""


def process_frame(frame, state, thickness):
    frame = cv2.flip(frame, 1)
    left = int(frame.shape[1] * ROI_START)
    roi = frame[:, left:]

    mask = get_hand_mask(hand_area(frame))
    x, y, raw_gesture, _ = get_fingertip(mask, min_contour_area=int(3000 * SCALE**2))
    if raw_gesture != "none":
        state.history.append(raw_gesture)
        gesture = Counter(state.history).most_common(1)[0][0]
    else:
        state.history.clear()
        gesture = "none"

    if state.canvas is None or state.canvas.shape != roi.shape:
        state.canvas = np.zeros(roi.shape, np.uint8)
        state.glow_layer = np.zeros(roi.shape, np.uint8)

    state.streak = state.streak + 1 if gesture == state.last_gesture else 1

    point = None
    if x is not None:
        x, y = x / SCALE, y / SCALE
        far = state.smooth is not None and np.hypot(x - state.smooth[0], y - state.smooth[1]) > MAX_JUMP
        state.jumps = state.jumps + 1 if far else 0
        if not far or state.jumps >= JUMP_HOLD:
            if state.smooth is not None and far:
                state.filter.reset()
                state.last_point = None
            fx, fy = state.filter((x, y))
            state.smooth = (float(fx), float(fy))
            state.jumps = 0
        point = (int(round(state.smooth[0])), int(round(state.smooth[1])))

    if gesture == "draw" and point is not None:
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
    elif gesture == "predict" and state.streak == PREDICT_HOLD:
        image28 = prepare_image(state.canvas)
        if not image28.any():
            state.result = "Draw something first"
        else:
            state.image28 = image28
            state.skeleton = skeletonize_image(image28)
            state.projection = projection_features(image28)
            label, confidence = recognize(image28, state.kind)
            state.result = f"{label}  ({confidence:.0%})"
    state.last_gesture = gesture

    roi[:] = cv2.addWeighted(roi, 0.78, state.canvas, 0.95, 0)
    if point is not None:
        cv2.circle(roi, point, 8, COLOR, -1)
        cv2.circle(roi, point, 12, (255, 255, 255), 1)
    cv2.rectangle(frame, (left, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 255, 0), 2)
    return frame, mask, gesture


def main():
    st.set_page_config(page_title="AirScribe", layout="wide")
    st.title("AirScribe ✍️")
    state = st.session_state
    if "history" not in state:
        init_state(state)

    thickness = st.sidebar.slider("Brush size", 8, 30, 20)

    choice = st.radio("What are you writing?  (choose with the mouse)",
                      ["🔤 Letters", "🔢 Digits"], horizontal=True)
    state.kind = "Digits" if "Digits" in choice else "Letters"
    run = st.toggle("Start camera")
    save_background = st.button("Save background (get your hand out of the green box)")
    st.caption("1 finger = draw · 2 = stop · 3 = predict · open palm = clear")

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
        projection_box.line_chart({"rows": state.projection[:28], "columns": state.projection[28:]},
                                  height=170)

    show_pipeline()
    if not run:
        return
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        st.error("Camera did not open. Close any other program using it.")
        return
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    needs_background = save_background or getattr(hand_segmentation, "_background", None) is None
    capture_at = time.time() + 3 if needs_background else None
    frame_count, last_time, fps, shown_result = 0, time.time(), 0.0, None
    try:
        while True:
            is_read, frame = camera.read()
            if not is_read:
                st.error("Could not read from the camera.")
                break
            if capture_at is not None and time.time() >= capture_at:
                set_background(hand_area(cv2.flip(frame, 1)))
                capture_at = None
            shown, mask, gesture = process_frame(frame, state, thickness)
            if capture_at is not None:
                cv2.putText(shown, f"Background in {int(capture_at - time.time()) + 1}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
            last_time = now
            video_box.image(shown, channels="BGR", output_format="JPEG")
            if frame_count % 5 == 0:
                mask_box.image(mask)
                text_box.markdown(f"# {state.result}\n\n**Gesture:** {gesture}\n\nFPS: {fps:.0f}")
            if state.result != shown_result:
                show_pipeline()
                shown_result = state.result
            frame_count += 1
    finally:
        camera.release()


if __name__ == "__main__":
    main()