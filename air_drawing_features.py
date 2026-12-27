from collections import Counter, deque
import math
import time
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from fingertip_gesture import get_fingertip
from hand_segmentation import get_hand_mask, set_background

# ==========================================================
# 1) Classical Image Processing & Feature Extraction (Labs)
# ==========================================================

# 8-connectivity chain code table: (dy, dx) -> direction code [0..7]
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

PALETTE = [
        ("Cyan", (255, 230, 90)),
        ("Gold", (0, 215, 255)),
        ("Crimson", (75, 35, 165)),
        ("Emerald", (140, 235, 80)),
        ("Violet", (235, 120, 185)),
]

CREATIVE_MODES = [
        "Normal",
        "Neon Glow",
        "Rainbow",
        "Mirror",
]


def prepare_binary_drawing(canvas_bgr: np.ndarray) -> np.ndarray:
    """تحويل لوحة الرسم إلى صورة ثنائية (Binary) وتنظيفها بعمليات مورفولوجية."""
    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def extract_chain_code(binary_img: np.ndarray) -> list[int]:
    """استخراج Chain Code (8-direction) لأكبر كونتور خارجي في الصورة الثنائية."""
    contours, _ = cv2.findContours(
            binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return []

    largest_contour = max(contours, key=cv2.contourArea).squeeze(axis=1)
    if largest_contour.ndim != 2 or len(largest_contour) < 2:
        return []

    chain = []
    n_pts = len(largest_contour)
    for i in range(n_pts):
        x1, y1 = largest_contour[i]
        x2, y2 = largest_contour[(i + 1) % n_pts]
        dy = int(np.clip(int(y2) - int(y1), -1, 1))
        dx = int(np.clip(int(x2) - int(x1), -1, 1))
        code = CHAIN_CODE_8.get((dy, dx))
        if code is not None:
            chain.append(code)

    return chain


def _smallest_circular_shift(seq: list[int]) -> list[int]:
    """أصغر إزاحة دائرية بخوارزمية O(n) بدل O(n^2)."""
    n = len(seq)
    i, j, k = 0, 1, 0
    while i < n and j < n and k < n:
        a, b = seq[(i + k) % n], seq[(j + k) % n]
        if a == b:
            k += 1
            continue
        if a > b:
            i += k + 1
        else:
            j += k + 1
        if i == j:
            j += 1
        k = 0
    start = min(i, j)
    return seq[start:] + seq[:start]


def extract_shape_number(chain: list[int]) -> tuple[list[int], np.ndarray]:
        if len(chain) < 2:
                return [], np.zeros(8, dtype=np.float32)

        first_diff = [
                (chain[(i + 1) % len(chain)] - chain[i]) % 8
                for i in range(len(chain))
        ]

        shape_seq = _smallest_circular_shift(first_diff)

        hist, _ = np.histogram(shape_seq, bins=8, range=(0, 8))
        hist = hist.astype(np.float32)

        total = hist.sum()
        norm_hist = hist / total if total > 0 else hist

        return shape_seq, norm_hist


def extract_geometric_descriptors(binary_img: np.ndarray) -> np.ndarray:
        contours, _ = cv2.findContours(
                binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
                return np.zeros(3, dtype=np.float32)

        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        _, _, w, h = cv2.boundingRect(cnt)

        aspect_ratio = w / h if h else 0
        extent = area / (w * h) if w * h else 0
        compactness = 4 * math.pi * area / perimeter**2 if perimeter else 0

        return np.array([aspect_ratio, extent, compactness], dtype=np.float32)

def extract_glcm_features(gray_img: np.ndarray) -> np.ndarray:
    """استخراج خصائص GLCM (Contrast, Homogeneity, Energy, Correlation) في 4 اتجاهات."""
    levels = 32
    quantized = (gray_img // (256 // levels)).astype(np.uint8)
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    glcm = graycomatrix(
            quantized,
            distances=[1],
            angles=angles,
            levels=levels,
            symmetric=True,
            normed=True,
    )

    properties = ["contrast", "homogeneity", "energy", "correlation"]

    features = [
        graycoprops(glcm, prop).flatten()
        for prop in properties
    ]
    return np.concatenate(features).astype(np.float32)

def analyze_drawing(canvas_bgr: np.ndarray) -> dict:
        gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
        binary_closed = prepare_binary_drawing(canvas_bgr)  
        chain = extract_chain_code(binary_closed)
        shape_seq, shape_hist = extract_shape_number(chain)

        geom_vec = extract_geometric_descriptors(binary_closed)
        glcm_vec = extract_glcm_features(gray)

        feature_vector = np.concatenate(
                [shape_hist, geom_vec, glcm_vec]
        ).astype(np.float32)

        return {
                "chain_len": len(chain),
                "shape_seq_preview": shape_seq[:24],
                "geom": geom_vec,
                "vector": feature_vector,
        }



# ==========================================================
# 2) Camera & Creative Drawing Modes
# ==========================================================


def open_camera():
    for idx in (0, 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            for _ in range(10):
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    print(f"Camera opened on index {idx} (CAP_DSHOW)")
                    return cap
            cap.release()

    for idx in (0, 1):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            for _ in range(10):
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    print(f"Camera opened on index {idx} (default backend)")
                    return cap
            cap.release()

    return None


def rainbow_color(hue_deg: float) -> tuple[int, int, int]:
    hsv = np.uint8([[[int(hue_deg) % 180, 230, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


class OneEuroFilter:
    """تنعيم متكيّف: قوي والإيد ثابتة (يشيل الرعشة) وخفيف وهي بتتحرك (يقلل التأخير)."""

    def __init__(self, min_cutoff=1.2, beta=0.02):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.reset()

    def reset(self):
        self.x = None
        self.dx = np.zeros(2)
        self.t = None

    def __call__(self, point):
        now = time.monotonic()
        p = np.array(point, dtype=float)
        if self.x is None:
            self.x, self.t = p, now
            return p
        dt = max(now - self.t, 1e-3)
        self.t = now

        def alpha(cutoff):
            return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

        self.dx += alpha(1.0) * ((p - self.x) / dt - self.dx)
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.dx)
        self.x = self.x + alpha(cutoff) * (p - self.x)
        return self.x


def smooth_curve(p0, p1, p2, steps=12):
    """منحنى Bezier من منتصف (p0,p1) لمنتصف (p1,p2) عشان الخط ما يبقاش مكسّر."""
    a, c, b = (np.add(p0, p1) / 2.0, np.array(p1, float), np.add(p1, p2) / 2.0)
    t = np.linspace(0, 1, steps)[:, None]
    pts = (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t**2 * b
    return np.round(pts).astype(np.int32)


def draw_stroke(canvas, glow_layer, pts, color, thickness, mode_name):
    paths = [pts]
    if mode_name == "Mirror":
        mirrored = pts.copy()
        mirrored[:, 0] = canvas.shape[1] - 1 - mirrored[:, 0]
        paths.append(mirrored)
    cv2.polylines(canvas, paths, False, color, thickness, cv2.LINE_AA)
    if mode_name == "Neon Glow":
        cv2.polylines(glow_layer, paths, False, color, thickness + 10, cv2.LINE_AA)


def compose(frame, canvas, glow_layer, has_glow):
    """الخطوط تظهر بلونها الحقيقي فوق الكاميرا (بدل الجمع اللي كان بيبهّتها)."""
    base = frame
    if has_glow:
        h, w = frame.shape[:2]
        small = cv2.resize(glow_layer, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (7, 7), 0)
        base = cv2.add(base, cv2.resize(small, (w, h)))
    b, g, r = cv2.split(canvas)
    keep = 255 - cv2.max(cv2.max(b, g), r)
    base = cv2.multiply(base, cv2.merge([keep, keep, keep]), scale=1 / 255)
    return cv2.add(base, canvas)


# ==========================================================
# 3) Side Toolbar
# ==========================================================


class SideToolbar:


    def __init__(self, width: int = 155):
        self.width = width
        self.color_boxes: list[tuple[int, int, int, int, int]] = []
        self.mode_boxes: list[tuple[int, int, int, int, int]] = []
        self.action_boxes: list[tuple[int, int, int, int, str]] = []
        self.pending_action: str | None = None
        self.selected_color_idx: int | None = None
        self.selected_mode_idx: int | None = None
       

    def _build_layout(self, cam_x_offset: int, height: int):
        self.color_boxes.clear()
        self.mode_boxes.clear()
        self.action_boxes.clear()

        x0 = cam_x_offset + 12
        x1 = cam_x_offset + self.width - 12

        y = 56
        radius = 13
        gap_x = 34
        for idx in range(len(PALETTE)):
            col = idx % 3
            row = idx // 3
            cx = x0 + 18 + col * gap_x
            cy = y + 14 + row * 34
            self.color_boxes.append(
                    (
                            cx - radius - 3,
                            cy - radius - 3,
                            cx + radius + 3,
                            cy + radius + 3,
                            idx,
                    )
            )

        y = 148
        btn_h = 28
        for idx in range(len(CREATIVE_MODES)):
            by0 = y + idx * (btn_h + 6)
            by1 = by0 + btn_h
            if by1 < height - 125:
                self.mode_boxes.append((x0, by0, x1, by1, idx))

        act_y = height - 116
        actions = [("clear", "Clear"), ("extract", "Features"), ("bg", "Set BG")]
        for i, (act_key, _) in enumerate(actions):
            ay0 = act_y + i * 33
            ay1 = ay0 + 28
            self.action_boxes.append((x0, ay0, x1, ay1, act_key))

    def draw(
            self,
            panel: np.ndarray,
            cam_x_offset: int,
            active_color_idx: int,
            active_mode_idx: int,
            is_rainbow: bool,
    ):
        h = panel.shape[0]
        self._build_layout(cam_x_offset, h)

        panel[:, cam_x_offset:] = (20, 16, 24)
        cv2.line(panel, (cam_x_offset, 0), (cam_x_offset, h), (75, 45, 135), 2)

        cv2.putText(
                panel,
                "COLORS",
                (cam_x_offset + 14, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 215, 255),
                1,
                cv2.LINE_AA,
        )

        for bx0, by0, bx1, by1, idx in self.color_boxes:
            _, bgr = PALETTE[idx]
            cx = (bx0 + bx1) // 2
            cy = (by0 + by1) // 2
            cv2.circle(panel, (cx, cy), 13, bgr, -1, lineType=cv2.LINE_AA)
            if idx == active_color_idx and not is_rainbow:
                cv2.circle(panel, (cx, cy), 16, (255, 255, 255), 2, lineType=cv2.LINE_AA)

        cv2.putText(
                panel,
                "MODES (E)",
                (cam_x_offset + 14, 138),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 215, 255),
                1,
                cv2.LINE_AA,
        )

        for bx0, by0, bx1, by1, idx in self.mode_boxes:
            selected = idx == active_mode_idx
            bg_col = (95, 45, 165) if selected else (38, 32, 46)
            border_col = (0, 215, 255) if selected else (90, 80, 105)
            cv2.rectangle(panel, (bx0, by0), (bx1, by1), bg_col, -1)
            cv2.rectangle(panel, (bx0, by0), (bx1, by1), border_col, 1)
            cv2.putText(
                    panel,
                    CREATIVE_MODES[idx],
                    (bx0 + 8, by0 + 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (248, 248, 248),
                    1,
                    cv2.LINE_AA,
            )

        cv2.putText(
                panel,
                "TOOLS",
                (cam_x_offset + 14, h - 124),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 215, 255),
                1,
                cv2.LINE_AA,
        )

        labels_map = {"clear": "Clear", "extract": "Features", "bg": "Set BG"}
        for bx0, by0, bx1, by1, act_key in self.action_boxes:
            cv2.rectangle(panel, (bx0, by0), (bx1, by1), (42, 36, 52), -1)
            cv2.rectangle(panel, (bx0, by0), (bx1, by1), (0, 195, 235), 1)
            cv2.putText(
                    panel,
                    labels_map[act_key],
                    (bx0 + 10, by0 + 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (245, 245, 245),
                    1,
                    cv2.LINE_AA,
            )

    def handle_mouse_click(self, mx: int, my: int):
        
        for bx0, by0, bx1, by1, idx in self.color_boxes:
            if bx0 <= mx <= bx1 and by0 <= my <= by1:
                self.selected_color_idx = idx
                return

        for bx0, by0, bx1, by1, idx in self.mode_boxes:
            if bx0 <= mx <= bx1 and by0 <= my <= by1:
                self.selected_mode_idx = idx
                return

        for bx0, by0, bx1, by1, act_key in self.action_boxes:
            if bx0 <= mx <= bx1 and by0 <= my <= by1:
                self.pending_action = act_key
                return

# ==========================================================
# 4) Main Application Loop
# ==========================================================


def _log_analysis(result: dict):
    vec = result["vector"]
    geom = result["geom"]
    print(
            f"[Lab Features] Chain pts: {result['chain_len']} | "
            f"Shape# (first 24): {result['shape_seq_preview']} | "
            f"AR={geom[0]:.3f}, Extent={geom[1]:.3f}, Compactness={geom[2]:.3f} | "
            f"Vector dim={len(vec)}"
    )


def main():
    cv2.destroyAllWindows()

    camera = open_camera()
    if camera is None:
        raise RuntimeError(
                "الكاميرا مش بتفتح أو مشغولة ببرنامج تاني (اقفل Zoom/Teams/Browser أو"
                " جرّب كاميرا خارجية)."
        )

    gesture_history = deque(maxlen=3)
    canvas = None
    glow_layer = None
    stroke: list[tuple[float, float]] = []  # آخر نقطتين في الخط الحالي
    point_filter = OneEuroFilter()
    last_draw_time = 0.0
    clear_reads: deque = deque()  # أوقات القراءات اللي شافت كف مفتوح
    last_frame_time = time.monotonic()
    fps = 0.0
    show_mask = False
    bg_capture_at: float | None = None
    has_glow = False

    min_move_px = 2.0
    max_jump_px = 160.0
    pen_grace_s = 0.15  # لو الإيد اختفت لحظة، الخط ما يتقطعش
    clear_window_s = 1.0  # بنبص على آخر ثانية
    clear_needed = 8      # عدد قراءات "كف مفتوح" خلالها عشان يمسح (مش لازم ورا بعض)

    color_idx = 0
    mode_idx = 0
    brush_thickness = 6
    hue_counter = 0.0
    last_analysis: dict | None = None
    extract_triggered = False
    failed_reads = 0

    toolbar = SideToolbar(width=155)
    window_name = "Air Drawing Studio"

    def on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            toolbar.handle_mouse_click(mx, my)

    cv2.imshow(
            window_name, np.zeros((480, 640 + toolbar.width, 3), dtype=np.uint8)
    )
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        is_read, frame = camera.read()
        if not is_read or frame is None:
            failed_reads += 1
            if failed_reads >= 30:
                print("تعذر استلام صور من الكاميرا لعدة محاولات، سيتم الإغلاق.")
                break
            continue
        failed_reads = 0

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        if canvas is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            glow_layer = np.zeros((h, w, 3), dtype=np.uint8)

        mask = get_hand_mask(frame)
        x, y, raw_gesture, fingers = get_fingertip(mask)

        if raw_gesture != "none":
            gesture_history.append(raw_gesture)
            smooth_gesture = Counter(gesture_history).most_common(1)[0][0]
        else:
            gesture_history.clear()
            smooth_gesture = "none"

        now = time.monotonic()
        if raw_gesture == "clear":
            clear_reads.append(now)
        while clear_reads and now - clear_reads[0] > clear_window_s:
            clear_reads.popleft()
        if len(clear_reads) >= 3:
            smooth_gesture = "clear"  # إيد بتتفتح: ما ترسمش وإنت بتمسح

        if smooth_gesture != "predict":
            extract_triggered = False

        if toolbar.selected_color_idx is not None:
            color_idx = toolbar.selected_color_idx
            toolbar.selected_color_idx = None
            if mode_idx == 2:
                mode_idx = 0

        if toolbar.selected_mode_idx is not None:
            mode_idx = toolbar.selected_mode_idx
            toolbar.selected_mode_idx = None

        pending_act = toolbar.pending_action
        toolbar.pending_action = None

        mode_name = CREATIVE_MODES[mode_idx]
        color_name, base_color = PALETTE[color_idx]

        if mode_name == "Rainbow":
            active_color = rainbow_color(hue_counter)
            active_label = "Rainbow"
        else:
            active_color = base_color
            active_label = color_name

        now = time.monotonic()
        curr_point = None
        if x is not None and y is not None:
            if now - last_draw_time > pen_grace_s and smooth_gesture != "draw":
                point_filter.reset()
            fx, fy = point_filter((x, y))
            curr_point = (int(round(fx)), int(round(fy)))

        if smooth_gesture == "draw" and curr_point is not None:
            if mode_name == "Rainbow":
                hue_counter = (hue_counter + 2.5) % 180
                active_color = rainbow_color(hue_counter)

            if stroke and math.dist(curr_point, stroke[-1]) > max_jump_px:
                stroke.clear()

            if not stroke:
                dot = np.array([curr_point, curr_point], dtype=np.int32)
                draw_stroke(canvas, glow_layer, dot, active_color, brush_thickness, mode_name)
                stroke.append(curr_point)
                has_glow = has_glow or mode_name == "Neon Glow"
            elif math.dist(curr_point, stroke[-1]) >= min_move_px:
                p0 = stroke[-2] if len(stroke) > 1 else stroke[-1]
                pts = smooth_curve(p0, stroke[-1], curr_point)
                if len(stroke) == 1:
                    pts = np.vstack([stroke[-1], pts]).astype(np.int32)
                draw_stroke(canvas, glow_layer, pts, active_color, brush_thickness, mode_name)
                stroke[:] = [stroke[-1], curr_point]
                has_glow = has_glow or mode_name == "Neon Glow"
            last_draw_time = now

        else:
            # رفع القلم: نكمل آخر نص قطعة من المنحنى
            lost = smooth_gesture == "none" and now - last_draw_time <= pen_grace_s
            if not lost:
                if len(stroke) > 1:
                    tail = np.array(
                            [np.add(stroke[0], stroke[1]) / 2, stroke[1]]
                    ).astype(np.int32)
                    draw_stroke(canvas, glow_layer, tail, active_color, brush_thickness, mode_name)
                stroke.clear()

        if len(clear_reads) >= clear_needed:
            canvas[:] = 0
            glow_layer[:] = 0
            has_glow = False
            stroke.clear()
        elif smooth_gesture == "predict" and not extract_triggered:
            extract_triggered = True
            if np.any(canvas):
                last_analysis = analyze_drawing(canvas)
                _log_analysis(last_analysis)
            else:
                print("Canvas is empty — draw something first!")

        if pending_act == "clear":
            canvas[:] = 0
            glow_layer[:] = 0
            has_glow = False
            stroke.clear()
            print("canvas cleared from toolbar")
        elif pending_act == "extract":
            if np.any(canvas):
                last_analysis = analyze_drawing(canvas)
                _log_analysis(last_analysis)
            else:
                print("Canvas is empty — draw something first!")
        elif pending_act == "bg":
            # مهلة عشان تشيل إيدك قبل ما الخلفية تتصوّر
            bg_capture_at = now + 3.0

        if bg_capture_at is not None and now >= bg_capture_at:
            set_background(frame)
            bg_capture_at = None
            print("background saved")

        cam_view = compose(frame, canvas, glow_layer, has_glow)

        if len(clear_reads) >= 3:
            done = int(200 * len(clear_reads) / clear_needed)
            cv2.putText(cam_view, "Hold to clear", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.rectangle(cam_view, (20, 80), (20 + done, 92), (0, 255, 255), -1)

        fps = 0.9 * fps + 0.1 / max(now - last_frame_time, 1e-3)
        last_frame_time = now
        cv2.putText(cam_view, f"FPS {fps:.0f}", (w - 90, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        if show_mask:  # D: ما الذي يعتبره البرنامج "إيد"
            small = cv2.resize(mask, (w // 3, h // 3))
            cam_view[h - 32 - h // 3 : h - 32, : w // 3] = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)

        if curr_point is not None:
            if smooth_gesture == "draw":
                cv2.circle(cam_view, curr_point, max(4, brush_thickness // 2 + 2), (255, 255, 255), 1, cv2.LINE_AA)
            else:
                cv2.circle(cam_view, curr_point, 7, (60, 60, 240), 2, cv2.LINE_AA)
        if bg_capture_at is not None:
            cv2.putText(cam_view, f"Move your hand away: {math.ceil(bg_capture_at - now)}",
                        (90, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)

        if mode_name == "Mirror":
            cv2.line(
                    cam_view,
                    (w // 2, 46),
                    (w // 2, h - 34),
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
            )

        full_view = np.zeros((h, w + toolbar.width, 3), dtype=np.uint8)
        full_view[:, :w] = cam_view

        toolbar.draw(
                full_view,
                cam_x_offset=w,
                active_color_idx=color_idx,
                active_mode_idx=mode_idx,
                is_rainbow=(mode_name == "Rainbow"),
        )

        cv2.rectangle(full_view, (0, 0), (w, 44), (24, 22, 28), -1)
        cv2.circle(full_view, (22, 22), 9, active_color, -1, lineType=cv2.LINE_AA)

        feat_info = (
                f" | dim={len(last_analysis['vector'])}"
                if last_analysis is not None
                else ""
        )
        status_str = (
                f"{smooth_gesture.upper()} ({fingers}f) | {mode_name} | {active_label}"
                f" | t={brush_thickness}{feat_info}"
        )
        cv2.putText(
                full_view,
                status_str,
                (40, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (245, 245, 245),
                2,
                cv2.LINE_AA,
        )

        cv2.rectangle(full_view, (0, h - 32), (w, h), (24, 22, 28), -1)
        cv2.putText(
                full_view,
                "Click Sidebar or Keys: E:Mode M:Color X:Clear B:BG D:Mask +/-:Size Q:Quit",
                (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
        )

        cv2.imshow(window_name, full_view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("d"):
            show_mask = not show_mask
        elif key == ord("b"):
            bg_capture_at = time.monotonic() + 3.0
        elif key == ord("c"):
            set_background(None)
            print("background cleared")
        elif key == ord("x"):
            canvas[:] = 0
            glow_layer[:] = 0
            has_glow = False
            stroke.clear()
            print("canvas cleared")
        elif key == ord("m"):
            color_idx = (color_idx + 1) % len(PALETTE)
            if mode_idx == 2:
                mode_idx = 0
            print(f"Switched color to: {PALETTE[color_idx][0]}")
        elif key == ord("e"):
            mode_idx = (mode_idx + 1) % len(CREATIVE_MODES)
            print(f"Switched creative mode to: {CREATIVE_MODES[mode_idx]}")
        elif key in (ord("+"), ord("=")):
            brush_thickness = min(24, brush_thickness + 2)
        elif key in (ord("-"), ord("_")):
            brush_thickness = max(2, brush_thickness - 2)
        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()