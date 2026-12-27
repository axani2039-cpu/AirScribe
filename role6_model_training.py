"""
Role 6 - Model Training & Evaluation
Models: SVM, Random Forest, XGBoost (+ GridSearchCV, Ablation, Confusion Matrix)

Expected dataset layout (one sub-folder per class, any image size / polarity):
    data/
        0/ img1.png img2.png ...
        1/ ...
    air_data/            <- optional: air-drawing samples collected by the team
        0/ ...           (same layout; used as a SEPARATE test set = domain gap)

Run:
    python role6_model_training.py --data_dir data --air_dir air_data --out_dir results

Outputs (in --out_dir):
    model.pkl               final model (used by the UI through predict())
    ablation.csv            every (feature set x model) result
    ablation_f1.md          markdown table to paste in the report
    tuning.csv              GridSearchCV results of the three models
    confusion_matrix.png    test-set confusion matrix of the final model
    report.txt              final numbers + classification report
    features_cache.npz      cached features (re-used with --reuse_cache)

Use from the UI (Role 1):
    from role6_model_training import predict
    label, confidence = predict(image)           # image = canvas / 28x28 / any size

Dependencies: numpy, opencv-python, scikit-image, scikit-learn, xgboost,
              joblib, matplotlib, pandas
Teammates' files (same folder): role4_drawing_engine.py, role5_feature_extraction.py
"""

import argparse
import hashlib
import time
import warnings
from pathlib import Path

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import LabelEncoder, StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
DEFAULT_OUT = Path(__file__).resolve().parent / "results"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

from role4_drawing_engine import IMG_SIZE, hog_features, prepare_image  # noqa: E402

# ----------------------------------------------------------------------
# Teammates' functions
#   Role 4 (preprocessing, HOG) and Role 5: real functions, imported.
#   Role 1 (projection): temporary stand-in below. When it is delivered,
#   replace the body of projection_features (keep the output FIXED length).
# ----------------------------------------------------------------------
try:
    from role5_feature_extraction import skeleton_chain_zoning_features
    ROLE5_AVAILABLE = True
except ImportError:  # keep the script usable without role 5
    ROLE5_AVAILABLE = False


# ----------------------------------------------------------------------
# 2) Feature groups (each returns a FIXED-length float32 vector)
# ----------------------------------------------------------------------
def pixel_features(img):
    """Baseline: raw pixels (784 values)."""
    return (img.astype(np.float32) / 255.0).ravel()


def projection_features(img):
    """Horizontal + vertical projection profiles (28 + 28 = 56 values).
    Stand-in for Role 1's projection_features()."""
    binary = img.astype(np.float32) / 255.0
    total = binary.sum() + 1e-6
    return np.concatenate([binary.sum(axis=1), binary.sum(axis=0)]).astype(np.float32) / total


def skeleton_chain_zoning(img):
    """Role 5: Shape-Number (8) + Chain-Code histogram (8) + Topology (3) + 4x4 Zoning (16) = 35 values."""
    return skeleton_chain_zoning_features(img)["feature_vector"].astype(np.float32)


FEATURE_FUNCTIONS = {
    "pixels": pixel_features,
    "projection": projection_features,
    "hog": hog_features,
    "skel_chain_zoning": skeleton_chain_zoning,
}
GROUP_ORDER = ["pixels", "projection", "hog", "skel_chain_zoning"]


def extract_groups(img):
    """All feature groups of one prepared image -> dict."""
    return {name: FEATURE_FUNCTIONS[name](img) for name in GROUP_ORDER
            if name != "skel_chain_zoning" or ROLE5_AVAILABLE}


def build_vector(groups_dict, group_names):
    """Concatenate the chosen groups in a FIXED canonical order."""
    ordered = [g for g in GROUP_ORDER if g in group_names]
    return np.concatenate([groups_dict[g] for g in ordered]).astype(np.float32)


# ----------------------------------------------------------------------
# 3) Data loading + feature extraction
# ----------------------------------------------------------------------
def load_folder_dataset(root, max_per_class=None, seed=SEED):
    """root/<label>/*.png -> (list of prepared 28x28 images, list of labels)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")

    rng = np.random.default_rng(seed)
    images, labels = [], []
    skipped = 0
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(f for f in class_dir.iterdir()
                       if f.suffix.lower() in IMAGE_EXTENSIONS)
        if max_per_class and len(files) > max_per_class:
            files = list(rng.choice(files, max_per_class, replace=False))
        for file in files:
            # np.fromfile + imdecode also works with Arabic folder/file names on Windows
            raw = cv2.imdecode(np.fromfile(str(file), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is None:
                skipped += 1
                continue
            images.append(prepare_image(raw))
            labels.append(class_dir.name)
    if skipped:
        print(f"  WARNING: {skipped} unreadable image file(s) in {root} were skipped")
    if not images:
        raise RuntimeError(f"No images found in {root} (expected root/<label>/*.png)")
    return images, labels


def extract_all_features(images, n_jobs=-1):
    """Compute every feature group for every image (parallel)."""
    results = Parallel(n_jobs=n_jobs)(delayed(extract_groups)(img) for img in images)
    return {name: np.vstack([r[name] for r in results]) for name in results[0]}


def cache_signature(args):
    """Changes whenever the data, the limit or the feature code changes."""
    here = Path(__file__).resolve().parent
    files = [here / f"{n}.py" for n in ("role4_drawing_engine", "role5_feature_extraction")]
    files.append(Path(__file__).resolve())
    for root in (args.data_dir, args.air_dir):
        if root:
            files += sorted(f for f in Path(root).rglob("*") if f.suffix.lower() in IMAGE_EXTENSIONS)
    parts = [str((args.data_dir, args.air_dir, args.max_per_class, ROLE5_AVAILABLE))]
    parts += [f"{f}|{f.stat().st_size}|{f.stat().st_mtime_ns}" for f in files if f.is_file()]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------
# 4) Models
# ----------------------------------------------------------------------
def make_model(name, probability=False, seed=SEED):
    if name == "SVM":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", C=10, gamma="scale",
                        probability=probability, random_state=seed)),
        ])
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                             n_jobs=-1, random_state=seed, eval_metric="mlogloss")
    raise ValueError(name)


PARAM_GRIDS = {
    "SVM": {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.01]},
    "RandomForest": {"n_estimators": [200, 400], "max_depth": [None, 20],
                     "max_features": ["sqrt", 0.3]},
    "XGBoost": {"max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1],
                "n_estimators": [200, 400]},
}
MODEL_NAMES = ["SVM", "RandomForest", "XGBoost"]


def predict_classes(model, X):
    """Same decision rule as predict(): highest probability (SVC.predict can differ)."""
    return np.argmax(model.predict_proba(X), axis=1)


def scores(y_true, y_pred):
    return (accuracy_score(y_true, y_pred),
            f1_score(y_true, y_pred, average="macro"))


# ----------------------------------------------------------------------
# 5) Ablation study
# ----------------------------------------------------------------------
def feature_sets():
    sets = {"Pixels (baseline)": ["pixels"],
            "Projection only": ["projection"],
            "HOG only": ["hog"]}
    if ROLE5_AVAILABLE:
        sets["Skeleton+Chain+Zoning only"] = ["skel_chain_zoning"]
        sets["HOG + Skeleton/Chain/Zoning"] = ["hog", "skel_chain_zoning"]
        sets["ALL (Projection+HOG+Skeleton/Chain/Zoning)"] = [
            "projection", "hog", "skel_chain_zoning"]
    else:
        sets["Projection + HOG"] = ["projection", "hog"]
    return sets


def run_ablation(feats, y, idx_train, idx_val, sets, air=None, air_train=None):
    """Train every model on every feature set; evaluate on validation (+air)."""
    rows = []
    for set_name, groups in sets.items():
        X = np.hstack([feats[g] for g in GROUP_ORDER if g in groups])
        for model_name in MODEL_NAMES:
            start = time.time()
            model = make_model(model_name)
            X_train, y_train = X[idx_train], y[idx_train]
            if air_train is not None:
                extra = np.hstack([air_train["feats"][g] for g in GROUP_ORDER if g in groups])
                X_train = np.vstack([X_train, extra])
                y_train = np.concatenate([y_train, air_train["y"]])
            model.fit(X_train, y_train)
            acc, f1 = scores(y[idx_val], model.predict(X[idx_val]))
            row = {"feature_set": set_name, "groups": "+".join(groups),
                   "model": model_name, "n_features": X.shape[1],
                   "val_acc": acc, "val_f1": f1}
            if air is not None:
                air_X = np.hstack([air["feats"][g] for g in GROUP_ORDER if g in groups])
                air_acc, air_f1 = scores(air["y"], model.predict(air_X))
                row.update({"air_acc": air_acc, "air_f1": air_f1})
            row["seconds"] = round(time.time() - start, 1)
            rows.append(row)
            print(f"  {set_name:45s} {model_name:13s} "
                  f"val F1={f1:.3f}" + (f"  air F1={row['air_f1']:.3f}" if air else ""))
    return pd.DataFrame(rows)


def to_markdown_table(df, value="val_f1"):
    table = df.pivot(index="feature_set", columns="model", values=value)
    table = table[[m for m in MODEL_NAMES if m in table.columns]]
    order = list(dict.fromkeys(df["feature_set"]))
    table = table.loc[order].round(4)
    header = "| Features | " + " | ".join(table.columns) + " |"
    sep = "|---|" + "---|" * len(table.columns)
    lines = [header, sep]
    for name, row in table.iterrows():
        lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 6) Confusion matrix
# ----------------------------------------------------------------------
def save_confusion_matrix(y_true, y_pred, class_names, path, title):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    fig, ax = plt.subplots(figsize=(0.55 * len(class_names) + 4,
                                    0.55 * len(class_names) + 3.5))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    if len(class_names) <= 20:
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_confusions(y_true, y_pred, class_names, k=5):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    np.fill_diagonal(cm, 0)
    pairs = [(cm[i, j], class_names[i], class_names[j])
             for i in range(cm.shape[0]) for j in range(cm.shape[1]) if cm[i, j] > 0]
    return sorted(pairs, reverse=True)[:k]


# ----------------------------------------------------------------------
# 7) Inference API used by the UI (Role 1)
# ----------------------------------------------------------------------
_BUNDLE_CACHE = {}


def predict(image, model_path=DEFAULT_OUT / "model.pkl"):
    """image (any size/polarity) -> (label, confidence in 0..1).
    Empty canvas -> ("", 0.0)."""
    if model_path not in _BUNDLE_CACHE:
        _BUNDLE_CACHE[model_path] = joblib.load(model_path)
    bundle = _BUNDLE_CACHE[model_path]

    prepared = prepare_image(image)
    if not prepared.any():          # empty canvas -> nothing to recognise
        return "", 0.0
    groups = extract_groups(prepared)
    vector = build_vector(groups, bundle["groups"]).reshape(1, -1)

    probabilities = bundle["model"].predict_proba(vector)[0]
    best = int(np.argmax(probabilities))
    label = bundle["label_encoder"].inverse_transform([best])[0]
    return str(label), float(probabilities[best])


# ----------------------------------------------------------------------
# 8) Main pipeline
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Role 6 - training & evaluation")
    parser.add_argument("--data_dir", required=True, help="root/<label>/*.png")
    parser.add_argument("--air_dir", default=None, help="air-drawing samples (same layout)")
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT))
    parser.add_argument("--max_per_class", type=int, default=None,
                        help="limit images per class (fast experiments)")
    parser.add_argument("--mix_air", type=float, default=0.0,
                        help="fraction (0..1) of air samples added to TRAINING; "
                             "the rest stays as the separate air test set")
    parser.add_argument("--final_features", default=None,
                        help="force groups, e.g. projection+hog+skel_chain_zoning "
                             "(default: best validation F1)")
    parser.add_argument("--final_model", default=None, choices=MODEL_NAMES,
                        help="force model (default: best validation F1)")
    parser.add_argument("--skip_tuning", action="store_true", help="skip GridSearchCV")
    parser.add_argument("--reuse_cache", action="store_true")
    parser.add_argument("--n_jobs", type=int, default=-1)
    args = parser.parse_args()
    if not 0.0 <= args.mix_air < 1.0:
        parser.error("--mix_air must be >= 0 and < 1 (some air samples are needed for testing)")

    forced = args.final_features.split("+") if args.final_features else None
    if forced:
        valid = [g for g in GROUP_ORDER if g != "skel_chain_zoning" or ROLE5_AVAILABLE]
        unknown = [g for g in forced if g not in valid]
        if unknown:
            parser.error(f"unknown feature groups {unknown}; choose from {valid}")
        forced = [g for g in GROUP_ORDER if g in forced]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "features_cache.npz"

    if not ROLE5_AVAILABLE:
        print("WARNING: role5_feature_extraction.py not found next to this file -> "
              "skeleton/chain/zoning features are skipped.")

    # ---- load data + features -------------------------------------------------
    signature = cache_signature(args)
    cache = None
    if args.reuse_cache and cache_path.exists():
        cache = np.load(cache_path, allow_pickle=True)
        if "signature" not in cache or str(cache["signature"]) != signature:
            print("Cache is out of date -> extracting features again")
            cache = None

    if cache is not None:
        print("Loading cached features ...")
        feats = {g: cache[f"f_{g}"] for g in GROUP_ORDER if f"f_{g}" in cache}
        labels = cache["labels"]
        air_feats = ({g: cache[f"a_{g}"] for g in GROUP_ORDER if f"a_{g}" in cache}
                     if "air_labels" in cache else None)
        air_labels = cache["air_labels"] if air_feats else None
    else:
        print("Loading images ...")
        images, labels = load_folder_dataset(args.data_dir, args.max_per_class)
        print(f"  {len(images)} images, {len(set(labels))} classes")
        t0 = time.time()
        feats = extract_all_features(images, args.n_jobs)
        print(f"  features extracted in {time.time() - t0:.1f}s")
        labels = np.array(labels)

        air_feats = air_labels = None
        if args.air_dir:
            air_images, air_labels_list = load_folder_dataset(args.air_dir)
            air_feats = extract_all_features(air_images, args.n_jobs)
            air_labels = np.array(air_labels_list)
            print(f"  air-drawing samples: {len(air_images)}")

        save = {f"f_{g}": v for g, v in feats.items()}
        save["labels"] = labels
        save["signature"] = signature
        if air_feats:
            save.update({f"a_{g}": v for g, v in air_feats.items()})
            save["air_labels"] = air_labels
        np.savez_compressed(cache_path, **save)

    encoder = LabelEncoder().fit(labels)
    class_names = list(encoder.classes_)
    y = encoder.transform(labels)

    # ---- split: 70 / 15 / 15 stratified ---------------------------------------
    idx = np.arange(len(y))
    idx_train, idx_rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    idx_val, idx_test = train_test_split(idx_rest, test_size=0.50, stratify=y[idx_rest],
                                         random_state=SEED)
    print(f"Split -> train {len(idx_train)} | val {len(idx_val)} | test {len(idx_test)}")

    # ---- air data: optional mixing into training ------------------------------
    air = None
    air_train = None
    if air_feats is not None:
        y_air = encoder.transform(air_labels)
        if args.mix_air > 0:
            a_idx = np.arange(len(y_air))
            a_train, a_test = train_test_split(a_idx, train_size=args.mix_air,
                                               stratify=y_air, random_state=SEED)
            air_train = {"feats": {g: v[a_train] for g, v in air_feats.items()},
                         "y": y_air[a_train]}
            air = {"feats": {g: v[a_test] for g, v in air_feats.items()},
                   "y": y_air[a_test]}
        else:
            air = {"feats": air_feats, "y": y_air}

    # half of the evaluation air samples chooses the model, the other half only tests it
    air_test = None
    if air is not None:
        sel, tst = train_test_split(np.arange(len(air["y"])), test_size=0.5,
                                    stratify=air["y"], random_state=SEED)
        air_test = {"feats": {g: v[tst] for g, v in air["feats"].items()}, "y": air["y"][tst]}
        air = {"feats": {g: v[sel] for g, v in air["feats"].items()}, "y": air["y"][sel]}
        print(f"Air samples -> selection {len(sel)} | test {len(tst)}")

    def with_air_train(X_main, y_main, groups):
        """Append the air-training samples (if any) to a training matrix."""
        if air_train is None:
            return X_main, y_main
        extra = np.hstack([air_train["feats"][g] for g in GROUP_ORDER if g in groups])
        return np.vstack([X_main, extra]), np.concatenate([y_main, air_train["y"]])

    # ---- 1) Ablation -----------------------------------------------------------
    print("\n== Ablation study (validation set) ==")
    sets = feature_sets()
    if forced and forced not in sets.values():
        sets["+".join(forced)] = forced
    ablation = run_ablation(feats, y, idx_train, idx_val, sets, air, air_train)
    ablation.to_csv(out / "ablation.csv", index=False)
    markdown = "## Validation macro-F1\n\n" + to_markdown_table(ablation, "val_f1")
    if air is not None:
        markdown += "\n\n## Air-drawing macro-F1 (selection half, not the final test)\n\n" + to_markdown_table(ablation, "air_f1")
    (out / "ablation_f1.md").write_text(markdown, encoding="utf-8")

    # ---- 2) choose feature set ------------------------------------------------
    # The raw-pixel baseline is only a comparison point, never the deployed model:
    # it can win on the validation set yet collapse on real air drawings.
    # With air data the score is the mean of validation F1 and air F1.
    use_air = air is not None
    criterion = "mean(validation F1, air-drawing F1)" if use_air else "validation F1"
    ablation["score"] = ((ablation["val_f1"] + ablation["air_f1"]) / 2
                         if use_air else ablation["val_f1"])
    if forced:
        final_groups = forced
    else:
        eligible = ablation[ablation["groups"] != "pixels"]
        final_groups = eligible.sort_values("score", ascending=False).iloc[0]["groups"].split("+")
    print(f"Selection criterion: {criterion} (pixel baseline excluded)")
    final_set_name = next(n for n, g in sets.items() if g == final_groups)

    X_all = np.hstack([feats[g] for g in GROUP_ORDER if g in final_groups])
    X_train, y_train = with_air_train(X_all[idx_train], y[idx_train], final_groups)

    # ---- 3) GridSearchCV for every model (TRAIN only), pick best on validation -
    candidates = [args.final_model] if args.final_model else MODEL_NAMES
    tuning_rows = []
    for name in candidates:
        params = {}
        if not args.skip_tuning:
            print(f"== GridSearchCV: {name} (3-fold, macro-F1) ==")
            search = GridSearchCV(make_model(name), PARAM_GRIDS[name], scoring="f1_macro",
                                  cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                                  n_jobs=1)
            search.fit(X_train, y_train)
            params = search.best_params_
        model = make_model(name, probability=True).set_params(**params)
        model.fit(X_train, y_train)
        acc, f1 = scores(y[idx_val], predict_classes(model, X_all[idx_val]))
        score = f1
        message = f"  {name}: val acc={acc:.4f}  val F1={f1:.4f}"
        if use_air:
            air_X_tuned = np.hstack([air["feats"][g] for g in GROUP_ORDER if g in final_groups])
            _, air_f1_tuned = scores(air["y"], predict_classes(model, air_X_tuned))
            score = (f1 + air_f1_tuned) / 2
            message += f"  air F1={air_f1_tuned:.4f}"
        print(message + f"  {params}")
        tuning_rows.append({"model": name, "val_acc": acc, "val_f1": f1,
                            "score": score, "params": params})
    pd.DataFrame(tuning_rows).to_csv(out / "tuning.csv", index=False)

    best = max(tuning_rows, key=lambda r: r["score"])
    final_model_name, best_params = best["model"], best["params"]
    val_acc, val_f1 = best["val_acc"], best["val_f1"]
    print(f"\nFinal configuration: {final_model_name} on [{final_set_name}]")

    # ---- 4) Final refit on train+val, evaluate ONCE on test --------------------
    idx_fit = np.concatenate([idx_train, idx_val])
    X_fit, y_fit = with_air_train(X_all[idx_fit], y[idx_fit], final_groups)
    final_model = make_model(final_model_name, probability=True).set_params(**best_params)
    final_model.fit(X_fit, y_fit)

    test_pred = predict_classes(final_model, X_all[idx_test])
    test_acc, test_f1 = scores(y[idx_test], test_pred)
    print(f"\nTEST  acc={test_acc:.4f}  macro-F1={test_f1:.4f}")

    save_confusion_matrix(y[idx_test], test_pred, class_names,
                          out / "confusion_matrix.png",
                          f"{final_model_name} - test set")
    confusions = top_confusions(y[idx_test], test_pred, class_names)

    report_lines = [
        f"Selection      : {criterion}; pixel baseline excluded"
        + (" (feature set forced by --final_features)" if forced else ""),
        f"Final model     : {final_model_name}",
        f"Feature set     : {final_set_name}  ({X_all.shape[1]} features)",
        f"Best parameters : {best_params or 'defaults (tuning skipped)'}",
        f"Validation      : acc={val_acc:.4f}  macro-F1={val_f1:.4f}",
        f"TEST            : acc={test_acc:.4f}  macro-F1={test_f1:.4f}",
    ]
    if air is not None:
        air_X = np.hstack([air_test["feats"][g] for g in GROUP_ORDER if g in final_groups])
        air_pred = predict_classes(final_model, air_X)
        air_acc, air_f1 = scores(air_test["y"], air_pred)
        gap = test_acc - air_acc
        report_lines += [f"AIR-DRAWING     : acc={air_acc:.4f}  macro-F1={air_f1:.4f}",
                         f"Domain gap      : {gap * 100:.1f} accuracy points "
                         f"(test - air){'  [air samples mixed into training: %.0f%%]' % (args.mix_air * 100) if air_train else ''}"]
        save_confusion_matrix(air_test["y"], air_pred, class_names,
                              out / "confusion_matrix_air.png",
                              f"{final_model_name} - air drawings")
    report_lines += ["", "Most confused pairs (true -> predicted : count):"]
    report_lines += [f"  {t} -> {p} : {c}" for c, t, p in confusions]
    report_lines += ["", classification_report(y[idx_test], test_pred,
                                               target_names=class_names, digits=4)]
    report = "\n".join(report_lines)
    (out / "report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)

    # ---- 5) Save the model for the UI ------------------------------------------
    joblib.dump({"model": final_model, "label_encoder": encoder,
                 "groups": final_groups, "classes": class_names,
                 "model_name": final_model_name, "image_size": IMG_SIZE},
                out / "model.pkl")
    print(f"\nSaved: {out / 'model.pkl'}")
    print("UI usage:  from role6_model_training import predict;"
          f"  predict(image, '{out / 'model.pkl'}')")


if __name__ == "__main__":
    main()
