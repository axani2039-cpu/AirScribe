# AirScribe ✍️

Write capital letters and digits in the air with your finger, and classical computer vision + machine learning recognize them. No deep learning is used.

## Pipeline

```
Webcam → Hand segmentation → Fingertip & gestures → Drawing → 28×28 image → Features → SVM → Letter / Digit
```

## Gestures

| Fingers | Action |
|:---:|---|
| 1 | Draw |
| 2, 4 or fist | Stop drawing |
| 3 | Predict |
| 5 (open palm) | Clear |

## Installation

```bash
git clone https://github.com/axani2039-cpu/AirScribe
cd AirScribe
pip install -r requirements.txt
```

Put the trained model at `results/model.pkl` (download: _add link_).

## Run the app

```bash
python -m streamlit run app.py --server.address localhost
```

1. Choose **Letters** or **Digits**.
2. Turn on **Start camera** and keep your hand out of the green box during the countdown (the background is saved).
3. Draw with one finger, then show three fingers to predict.

The **Predict now**, **Clear canvas** and **Save background** buttons are also available.

## Training

Download the EMNIST ByClass `gzip.zip` file into the project folder, then run:

```bash
python data_prep.py
python role6_model_training.py --data_dir data
```

- Data: EMNIST ByClass, 36 classes (0–9, A–Z), 500 images per class
- Split: 70% train, 15% validation, 15% test
- Features (1376): projection profiles (56), HOG (1296), skeleton shape number + zoning (24)

## Results

| Model | Validation macro-F1 |
|---|:---:|
| **SVM (RBF)** | **0.880** |
| XGBoost | 0.869 |
| Random Forest | 0.851 |

Final SVM on the test set: **accuracy 89.2%**, macro-F1 0.892 (all 36 classes).

## Limitations

- Skin-color segmentation is sensitive to lighting and skin-like backgrounds.
- Similar shapes are confused (`O`/`0`, `I`/`1`, `5`/`S`), so the app asks for Letters or Digits.
- The model was trained on handwriting on paper, not on air drawing.

## Team

| Member | Role | Files |
|---|---|---|
| Abdelrhman | Team lead, data, UI | `data_prep.py`, `app.py` |
| Hager | Hand segmentation | `hand_segmentation.py` |
| Axani | Fingertip & gestures | `fingertip_gesture.py` |
| Safa | Drawing engine | `air_drawing_features.py`, `role4_drawing_engine.py` |
| Abdullah | Feature extraction | `role5_feature_extraction.py` |
| Gharam | Training & evaluation | `role6_model_training.py` |
