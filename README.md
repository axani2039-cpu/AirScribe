# AirScribe ✍️

**Draw in the air with your finger and let classical computer vision + machine learning recognize what you drew.**

AirScribe tracks your hand through a webcam, follows your index fingertip, turns the air-drawn stroke into a 28×28 image, and classifies it with a classical ML model (SVM / Random Forest / XGBoost) trained on hand-crafted features. No deep learning is used: every step is built from classical image-processing techniques.

> **Alternative project names:** `FingerCanvas`, `SkyPen`, `AirInk`, `Handwave`

---

## How it works

```
Webcam frame
   │
   ▼
Hand Segmentation ──► binary hand mask
   │
   ▼
Fingertip Tracking & Gestures ──► (x, y) + gesture (draw / stop / predict / clear)
   │
   ▼
Drawing Engine ──► smoothed stroke ──► 28×28 canvas image
   │
   ▼
Feature Extraction (HOG, projection profiles, skeleton / chain code / zoning)
   │
   ▼
Trained model ──► (label, confidence)
```

## Gesture controls

| Fingers | Gesture | Action |
|:-------:|:-------:|--------|
| 0 (fist) | `stop` | Stop drawing |
| 1 | `draw` | Draw (pen down) |
| 2 | `stop` | Stop drawing (pen up) |
| 3 | `predict` | Recognize the drawing |
| 4 | `stop` | Stop drawing |
| 5 (open palm) | `clear` | Clear the canvas |

## Team modules

| # | Module | Algorithms | Main outputs |
|---|--------|-----------|--------------|
| 1 | **Team Lead + Data + UI** | Otsu / Adaptive Threshold + Morphology for data cleaning, Projection Profiles, Streamlit / Gradio UI | Split dataset, `projection_features(image)`, working UI, proposal, report, video |
| 2 | **Hand Segmentation** | HSV / YCrCb thresholding + Morphology + Connected Components | `get_hand_mask(frame) -> mask` |
| 3 | **Fingertip Tracking & Gestures** | Contours + Convex Hull + Convexity Defects + finger counting | `get_fingertip(mask) -> (x, y, gesture, fingers)` |
| 4 | **Drawing Engine** | Moving Average + Kalman Filter + Crop + Resize + HOG | `get_canvas_image()` (28×28), `hog_features(image)`, data-collection tool |
| 5 | **Feature Extraction** | Skeletonization + Chain Code + Shape Number + Zoning | `skeleton_chain_zoning_features(image)` and a document explaining every feature |
| 6 | **Model Training & Evaluation** | SVM + Random Forest + XGBoost + GridSearchCV + Ablation | `model.pkl`, `predict(image) -> (label, confidence)`, result tables |

### Team

| # | Member | Role |
|---|--------|------|
| 1 | _name_ | Team Lead + Data + UI |
| 2 | _name_ | Hand Segmentation |
| 3 | _name_ | Fingertip Tracking & Gestures |
| 4 | _name_ | Drawing Engine |
| 5 | _name_ | Feature Extraction |
| 6 | _name_ | Model Training & Evaluation |

## Project status

| Module | Status |
|--------|--------|
| 2 · Hand Segmentation | Implemented (`hand_segmentation.py`) |
| 3 · Fingertip Tracking & Gestures | Implemented (`fingertip_gesture.py`) |
| 1, 4, 5, 6 | In progress |

## Installation

```bash
git clone <repo-url>
cd <repo-folder>
pip install -r requirements.txt
```

Requires Python 3.9+ and a webcam.

## Running the hand-tracking demo

Keep `hand_segmentation.py` and `fingertip_gesture.py` in the same folder, then run:

```bash
python fingertip_gesture.py
```

| Key | Action |
|-----|--------|
| `B` | Save the current frame as the background (point the camera at the scene **without** your hand first) |
| `C` | Clear the saved background (color-only segmentation) |
| `Q` | Quit |

The window shows the fingertip (red dot) and the recognized gesture. For best results, raise your hand with the wrist at the bottom of the frame and use even lighting.

To test only the segmentation:

```bash
python hand_segmentation.py
```

(`S` additionally saves a sample image next to the script.)

## Using the functions from code

```python
import cv2
from hand_segmentation import get_hand_mask
from fingertip_gesture import get_fingertip

frame = cv2.imread("frame.png")                          # BGR image
mask = get_hand_mask(frame)                              # uint8 (H, W), 0 or 255
x, y, gesture, fingers = get_fingertip(mask)             # (None, None, "none", 0) if no hand
```

## Tuning

If finger counting is off for your camera or hand size, adjust these constants at the top of `fingertip_gesture.py`:

| Constant | Meaning |
|----------|---------|
| `MIN_GAP_DEPTH_RATIO` | Minimum depth of a gap between two fingers (relative to palm radius) |
| `FINGERTIP_REACH_RATIO` | How far from the palm center a hull point must be to count as a fingertip |
| `POINT_REACH_RATIO` | Reach needed to count a single raised finger when there are no gaps |

## Repository structure

```
.
├── hand_segmentation.py     # get_hand_mask, set_background
├── fingertip_gesture.py     # get_fingertip + gesture demo
├── requirements.txt
└── README.md
```

More folders (data, drawing engine, features, training, UI) will be added as the other modules land.
