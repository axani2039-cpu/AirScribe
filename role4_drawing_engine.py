"""تجهيز صورة الحرف + HOG (الأجزاء اللي كود عضو 6 محتاجها من عضو 4).

نفس prepare_image بتتستخدم على صور الداتا وقت التدريب وعلى الرسمة وقت العرض.
"""
import cv2
import numpy as np
from skimage.feature import hog

IMG_SIZE = 28       # مقاس الصورة النهائية
LETTER_SIZE = 20    # مقاس الحرف جواها (الباقي حواف سودا)


def prepare_image(image):
    """أي صورة (رمادي أو ملونة، أي مقاس) -> صورة 28x28 uint8، الحرف أبيض على أسود."""
    if image is None or image.size == 0:
        raise ValueError("image is empty")
    # في الصور الملونة ناخد أعلى قناة، عشان الألوان الغامقة في الرسم متضيعش
    gray = image[:, :, :3].max(axis=2) if image.ndim == 3 else image
    gray = gray.astype(np.uint8)
    empty = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    if int(gray.max()) - int(gray.min()) < 30:      # مفيش رسمة
        return empty

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(binary) > binary.size / 2:  # حرف أسود على أبيض -> نقلبها
        binary = cv2.bitwise_not(binary)

    # نشيل النقط الصغيرة المنعزلة (أقل من 10% من أكبر جزء) عشان متأثرش على الـ Crop
    count, parts, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(areas >= 0.1 * areas.max())
    binary = np.where(np.isin(parts, keep), 255, 0).astype(np.uint8)

    # Crop على حدود الحرف
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(binary))
    letter = binary[y:y + h, x:x + w]

    # نخليها مربعة عشان الحرف ميتمطش
    side = max(w, h)
    square = np.zeros((side, side), np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top + h, left:left + w] = letter

    # Resize وتوسيط
    margin = (IMG_SIZE - LETTER_SIZE) // 2
    empty[margin:margin + LETTER_SIZE, margin:margin + LETTER_SIZE] = cv2.resize(
        square, (LETTER_SIZE, LETTER_SIZE), interpolation=cv2.INTER_AREA)
    return empty


def hog_features(image):
    """صورة 28x28 -> 1296 رقم بيوصفوا اتجاهات الخطوط."""
    return hog(image, orientations=9, pixels_per_cell=(4, 4),
               cells_per_block=(2, 2)).astype(np.float32)
