"""
Role 5 - Feature Extraction
Algorithms: Skeletonization, Chain Code, Shape Number, and Zoning.

Input:
    image: grayscale, BGR, or binary drawing image.
            Foreground strokes may be white on black OR black on white.

Main output:
    skeleton_chain_zoning_features(image)

Feature vector:
    8 values  - normalized Shape Number histogram
    16 values - 4x4 Zoning occupancy values
    Total     - 24 float32 values

Dependencies:
    numpy, opencv-python, scikit-image
"""

from collections import deque
from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage.morphology import skeletonize


# 8-direction chain-code convention:
# 0=right, 1=up-right, 2=up, 3=up-left,
# 4=left, 5=down-left, 6=down, 7=down-right.
CHAIN_CODE_8 = {
    (0, 1): 0,
    (-1, 1): 1,
    (-1, 0): 2,
    (-1, -1): 3,
    (0, -1): 4,
    (1, -1): 5,
    (1, 0): 6,
    (1, 1): 7,
}


def _to_binary(image: np.ndarray) -> np.ndarray:
    """
    Convert an input image to a binary image:
    foreground = 255, background = 0.

    Supports grayscale, BGR, and already-binary images.
    Otsu thresholding is used for non-binary images. The less-populated
    side is treated as the drawing, which supports both common polarities.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty NumPy array")

    if image.ndim == 3:
        if image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError("Color image must have 3 (BGR) or 4 (BGRA) channels")
    elif image.ndim == 2:
        gray = image.copy()
    else:
        raise ValueError("image must be a 2D grayscale or 3D color image")

    gray = np.asarray(gray, dtype=np.uint8)

    # Keep an existing binary image's polarity decision consistent.
    unique_values = np.unique(gray)
    if len(unique_values) <= 2:
        binary = np.where(gray > 0, 255, 0).astype(np.uint8)
    else:
        _, thresholded = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        binary = thresholded

    foreground_ratio = np.count_nonzero(binary) / binary.size

    # A drawing is normally smaller than its background.
    # Invert if the white region occupies more than half the image.
    if foreground_ratio > 0.5:
        binary = cv2.bitwise_not(binary)

    return binary


def skeletonize_image(image: np.ndarray) -> np.ndarray:
    """
    Reduce each drawing stroke to a one-pixel-wide skeleton.

    Returns:
        uint8 image with values 0 and 255.
    """
    binary = _to_binary(image)
    skeleton = skeletonize(binary > 0)
    return (skeleton.astype(np.uint8) * 255)


def _neighbors(point: Tuple[int, int],
               skeleton_points: set) -> List[Tuple[int, int]]:
    """Return the 8-connected skeleton neighbors of one pixel."""
    row, col = point
    result = []

    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            candidate = (row + dr, col + dc)
            if candidate in skeleton_points:
                result.append(candidate)

    return result


def _bfs_farthest(start: Tuple[int, int], adjacency: Dict):
    """Breadth-first search; returns farthest point and parent map."""
    queue = deque([start])
    distance = {start: 0}
    parent = {start: None}
    farthest = start

    while queue:
        current = queue.popleft()
        if distance[current] > distance[farthest]:
            farthest = current

        for neighbor in adjacency[current]:
            if neighbor not in distance:
                distance[neighbor] = distance[current] + 1
                parent[neighbor] = current
                queue.append(neighbor)

    return farthest, parent


def _longest_skeleton_path(skeleton: np.ndarray) -> List[Tuple[int, int]]:
    """
    Find a representative principal path through the skeleton.

    For tree-like drawings, two BFS passes approximate the graph diameter.
    If the skeleton has branches, the returned path represents its longest
    principal route; the full skeleton is still used by Zoning.
    """
    rows, cols = np.where(skeleton > 0)
    points = set(zip(rows.tolist(), cols.tolist()))

    if len(points) < 2:
        return []

    adjacency = {point: _neighbors(point, points) for point in points}

    # Find one connected component so disconnected noise is not mixed in.
    start = next(iter(points))
    first_far, _ = _bfs_farthest(start, adjacency)
    second_far, parent = _bfs_farthest(first_far, adjacency)

    path = []
    current = second_far
    while current is not None:
        path.append(current)
        current = parent[current]

    path.reverse()
    return path


def extract_skeleton_chain_code(skeleton: np.ndarray) -> List[int]:
    """
    Extract an 8-direction Chain Code from the principal skeleton path.

    Each number represents the direction from one skeleton pixel to
    the next pixel. The result is a variable-length list of integers 0..7.
    """
    if skeleton is None or skeleton.size == 0:
        return []

    path = _longest_skeleton_path(skeleton)
    chain = []

    for index in range(len(path) - 1):
        row1, col1 = path[index]
        row2, col2 = path[index + 1]
        delta = (int(np.sign(row2 - row1)), int(np.sign(col2 - col1)))
        code = CHAIN_CODE_8.get(delta)
        if code is not None:
            chain.append(code)

    return chain


def _minimum_circular_shift(sequence: List[int]) -> List[int]:
    """Return the lexicographically smallest circular rotation."""
    if not sequence:
        return []

    return min(
        sequence[index:] + sequence[:index]
        for index in range(len(sequence))
    )


def extract_shape_number(chain_code: List[int]) -> Tuple[List[int], np.ndarray]:
    """
    Calculate a rotation- and starting-point-normalized Shape Number.

    Steps:
      1. First difference of consecutive chain directions (modulo 8).
      2. Minimum circular shift to reduce starting-point dependence.
      3. 8-bin normalized histogram for a fixed-length numeric descriptor.

    Returns:
        shape_sequence: variable-length normalized direction-change sequence
        shape_histogram: 8 float32 values
    """
    if chain_code is None or len(chain_code) < 2:
        return [], np.zeros(8, dtype=np.float32)

    first_difference = [
        (chain_code[(i + 1) % len(chain_code)] - chain_code[i]) % 8
        for i in range(len(chain_code))
    ]

    shape_sequence = _minimum_circular_shift(first_difference)

    histogram, _ = np.histogram(
        shape_sequence, bins=8, range=(0, 8)
    )
    histogram = histogram.astype(np.float32)

    total = float(histogram.sum())
    if total > 0:
        histogram /= total

    return shape_sequence, histogram


def extract_zoning_features(skeleton: np.ndarray,
                            rows: int = 4,
                            cols: int = 4) -> np.ndarray:
    """
    Divide the skeleton into a rows x cols grid and calculate the
    foreground-pixel ratio in each zone.

    Returns a fixed-length float32 vector in row-major order.
    """
    if skeleton is None or skeleton.size == 0:
        raise ValueError("skeleton must be a non-empty image")
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive integers")

    binary = (skeleton > 0).astype(np.uint8)
    height, width = binary.shape
    features = []

    for row_index in range(rows):
        y_start = round(row_index * height / rows)
        y_end = round((row_index + 1) * height / rows)

        for col_index in range(cols):
            x_start = round(col_index * width / cols)
            x_end = round((col_index + 1) * width / cols)

            zone = binary[y_start:y_end, x_start:x_end]
            zone_area = zone.size
            occupancy = (
                float(np.count_nonzero(zone)) / zone_area
                if zone_area > 0 else 0.0
            )
            features.append(occupancy)

    return np.asarray(features, dtype=np.float32)


def skeleton_chain_zoning_features(image: np.ndarray) -> dict:
    """
    Main function required by Role 5.

    Args:
        image: drawing image (grayscale, BGR, or binary).

    Returns:
        {
            "skeleton": 2D uint8 skeleton image,
            "chain_code": list of 8-direction codes,
            "shape_number": list of direction differences,
            "shape_histogram": 8 float32 values,
            "zoning_features": 16 float32 values,
            "feature_vector": 24 float32 values
        }

    The feature_vector is ready to be passed to a classifier.
    """
    skeleton = skeletonize_image(image)

    chain_code = extract_skeleton_chain_code(skeleton)
    shape_number, shape_histogram = extract_shape_number(chain_code)
    zoning_features = extract_zoning_features(skeleton, rows=4, cols=4)

    feature_vector = np.concatenate(
        [shape_histogram, zoning_features]
    ).astype(np.float32)

    return {
        "skeleton": skeleton,
        "chain_code": chain_code,
        "shape_number": shape_number,
        "shape_histogram": shape_histogram,
        "zoning_features": zoning_features,
        "feature_vector": feature_vector,
    }


if __name__ == "__main__":
    # Simple test with a white drawing on a black background.
    test_image = np.zeros((100, 100), dtype=np.uint8)
    cv2.line(test_image, (20, 80), (50, 20), 255, 9)
    cv2.line(test_image, (50, 20), (80, 80), 255, 9)
    cv2.line(test_image, (35, 55), (65, 55), 255, 9)

    result = skeleton_chain_zoning_features(test_image)

    print("Chain Code length:", len(result["chain_code"]))
    print("Shape Number:", result["shape_number"])
    print("Shape Histogram shape:", result["shape_histogram"].shape)
    print("Zoning Features shape:", result["zoning_features"].shape)
    print("Final Feature Vector shape:", result["feature_vector"].shape)

    cv2.imshow("Original Drawing", test_image)
    cv2.imshow("Skeleton", result["skeleton"])
    cv2.waitKey(0)
    cv2.destroyAllWindows()
