"""عضو 1: تجهيز الداتا من EMNIST ByClass.

بيطلع data/0 ... data/9 و data/A ... data/Z (36 فولدر)، بعدد متساوي من الصور لكل واحد.
حط ملف التحميل (gzip.zip) في فولدر المشروع وشغل:  python data_prep.py
"""
import gzip
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

PER_CLASS = 500
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"   # نفس ترتيب أرقام EMNIST من 0 لـ 35
SEED = 42


def projection_features(img):
    """مجموع الـ pixels في كل صف وكل عمود (28 + 28 = 56 رقم)، مقسوم على المجموع."""
    binary = img.astype(np.float32) / 255.0
    total = binary.sum() + 1e-6
    return np.concatenate([binary.sum(axis=1), binary.sum(axis=0)]).astype(np.float32) / total


def read_member(archive, suffix, header_bytes):
    name = next(n for n in archive.namelist() if n.endswith(suffix))
    with archive.open(name) as member:
        return np.frombuffer(gzip.decompress(member.read()), np.uint8, offset=header_bytes)


def clean(image):
    """Otsu threshold + Morphology closing."""
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))


def main():
    zips = sorted(Path(".").glob("*gzip*.zip"))
    if not zips:
        sys.exit("gzip.zip not found in this folder")
    with zipfile.ZipFile(zips[0]) as archive:
        print("Reading", zips[0], "(takes a minute) ...")
        images = read_member(archive, "emnist-byclass-train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
        labels = read_member(archive, "emnist-byclass-train-labels-idx1-ubyte.gz", 8)

    rng = np.random.default_rng(SEED)
    for index, name in enumerate(CLASSES):
        found = np.flatnonzero(labels == index)
        chosen = rng.choice(found, min(PER_CLASS, len(found)), replace=False)
        folder = Path("data") / name
        folder.mkdir(parents=True, exist_ok=True)
        for number, i in enumerate(chosen):
            # صور EMNIST متخزنة مقلوبة (transposed) فبنعدلها
            cv2.imwrite(str(folder / f"{number}.png"), clean(images[i].T))
        print(f"  {name}: {len(chosen)} images")
    print("Done -> data/")


if __name__ == "__main__":
    main()
