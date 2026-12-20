"""Pipeline thị giác máy tính: Nhận diện bàn cờ (YOLO-Seg) + Nhận diện quân cờ (YOLO-Detect)
và ánh xạ tọa độ chân đế qua ma trận phối cảnh Homography H lên lưới 8x8.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from .board_corners import (
    align_board_padded_8dof,
    backproject_grid_corners,
    fit_quad_from_mask_lines,
    polish_corners_micro_8dof,
    propose_quads_from_chess_xcorners,
    strict_checkerboard_alignment_score,
)
from .error_handler import ErrorReport
from .preprocessing import LightingMetrics, PreprocessConfig, analyze_lighting_quality, preprocess_image

FILES = ["a", "b", "c", "d", "e", "f", "g", "h"]
RANKS = ["8", "7", "6", "5", "4", "3", "2", "1"]

CLASS_TO_FEN: dict[str, str] = {
    "white-pawn": "P",
    "white-rook": "R",
    "white-knight": "N",
    "white-bishop": "B",
    "white-queen": "Q",
    "white-king": "K",
    "black-pawn": "p",
    "black-rook": "r",
    "black-knight": "n",
    "black-bishop": "b",
    "black-queen": "q",
    "black-king": "k",
}

FEN_TO_VI: dict[str, str] = {
    "P": "Tốt trắng",
    "R": "Xe trắng",
    "N": "Mã trắng",
    "B": "Tượng trắng",
    "Q": "Hậu trắng",
    "K": "Vua trắng",
    "p": "Tốt đen",
    "r": "Xe đen",
    "n": "Mã đen",
    "b": "Tượng đen",
    "q": "Hậu đen",
    "k": "Vua đen",
}


@dataclass
class DetectedPiece:
    class_name: str
    fen_char: str
    vi_name: str
    confidence: float
    bbox: list[float]  # [x1, y1, x2, y2] in original image
    foot_orig: list[float]  # [px, py] in original image
    foot_warped: list[float]  # [wx, wy] in 800x800 warped board
    square: str | None  # e.g., "e2" or None if outside board
    row: int | None  # 0..7 (0 = rank 8, 7 = rank 1)
    col: int | None  # 0..7 (0 = file a, 7 = file h)
    on_board: bool
    low_confidence: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_name": self.class_name,
            "fen_char": self.fen_char,
            "vi_name": self.vi_name,
            "confidence": round(self.confidence, 4),
            "bbox": [round(v, 1) for v in self.bbox],
            "foot_orig": [round(v, 1) for v in self.foot_orig],
            "foot_warped": [round(v, 1) for v in self.foot_warped],
            "square": self.square,
            "row": self.row,
            "col": self.col,
            "on_board": self.on_board,
            "low_confidence": self.low_confidence,
        }


@dataclass
class VisionResult:
    success: bool
    board_confidence: float = 0.0
    board_method_used: str = "hybrid"  # "hybrid" | "model_only" | "xla_only" | "manual"
    corner_mode: str = "auto"  # "auto" | "manual"
    image_size: list[int] = field(default_factory=lambda: [0, 0])  # [width, height]
    corners: list[list[float]] = field(default_factory=list)
    grid_bounds: list[int] = field(default_factory=lambda: [0, 0, 799, 799])  # [x0, y0, x1, y1]
    grid_method: str = "hough_auto"
    hough_lines_count: dict[str, int] = field(default_factory=lambda: {"vertical": 0, "horizontal": 0})
    orientation_used: str = "white_left"
    board_matrix: list[list[str | None]] = field(default_factory=lambda: [[None] * 8 for _ in range(8)])
    confidence_matrix: list[list[float]] = field(default_factory=lambda: [[0.0] * 8 for _ in range(8)])
    piece_map: dict[str, str] = field(default_factory=dict)  # {"e2": "P", ...}
    square_confidences: dict[str, float] = field(default_factory=dict)  # {"e2": 0.94, ...}
    board_fen_placement: str = "8/8/8/8/8/8/8/8"
    detections: list[DetectedPiece] = field(default_factory=list)
    off_board_count: int = 0
    low_conf_squares: list[str] = field(default_factory=list)
    suspected_missing_squares: list[str] = field(default_factory=list)
    invalid_squares: list[str] = field(default_factory=list)
    ensemble_recovered_squares: list[str] = field(default_factory=list)
    foot_anchor_used: float = 0.78
    position_validation: dict[str, Any] | None = None
    lighting: LightingMetrics | None = None
    report: ErrorReport = field(default_factory=ErrorReport)
    processing_ms: float = 0.0
    homography_total: list[list[float]] | None = None
    annotated_bgr: np.ndarray | None = None
    preprocessed_bgr: np.ndarray | None = None
    edges_hough_bgr: np.ndarray | None = None
    warped_bgr: np.ndarray | None = None
    warped_grid_bgr: np.ndarray | None = None

    def to_metadata(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "board_confidence": round(self.board_confidence, 4),
            "board_method_used": self.board_method_used,
            "corner_mode": self.corner_mode,
            "image_size": self.image_size,
            "corners": [[round(x, 1), round(y, 1)] for x, y in self.corners],
            "grid_bounds": self.grid_bounds,
            "grid_method": self.grid_method,
            "hough_lines_count": self.hough_lines_count,
            "homography_total": (
                [[round(float(v), 5) for v in row] for row in self.homography_total]
                if self.homography_total
                else None
            ),
            "orientation_used": self.orientation_used,
            "board_fen_placement": self.board_fen_placement,
            "piece_map": self.piece_map,
            "square_confidences": {sq: round(v, 4) for sq, v in self.square_confidences.items()},
            "piece_count": len(self.piece_map),
            "off_board_count": self.off_board_count,
            "low_conf_squares": self.low_conf_squares,
            "suspected_missing_squares": self.suspected_missing_squares,
            "invalid_squares": self.invalid_squares,
            "ensemble_recovered_squares": self.ensemble_recovered_squares,
            "foot_anchor_used": round(self.foot_anchor_used, 3),
            "position_validation": self.position_validation,
            "detections": [d.to_dict() for d in self.detections if d.on_board],
            "lighting": self.lighting.to_dict() if self.lighting else None,
            "processing_ms": round(self.processing_ms, 1),
            "report": self.report.to_dict(),
        }


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm góc theo chiều kim đồng hồ bắt đầu từ Top-Left: [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cw = pts[np.argsort(angles)]
    tl_idx = int(np.argmin(cw[:, 0] + cw[:, 1]))
    return np.roll(cw, -tl_idx, axis=0).astype(np.float32)


def _hull_to_quad(contour: np.ndarray) -> np.ndarray | None:
    if contour is None or len(contour) < 4:
        return None
    hull = cv2.convexHull(contour.astype(np.float32))
    peri = cv2.arcLength(hull, True)
    if peri <= 1e-3:
        return None
    for eps_ratio in np.linspace(0.005, 0.15, 60):
        approx = cv2.approxPolyDP(hull, float(eps_ratio * peri), True)
        if len(approx) == 4:
            return order_corners(approx.reshape(4, 2))
    pts = hull.reshape(-1, 2)
    if len(pts) < 4:
        return None
    return order_corners(
        np.array(
            [
                pts[np.argmin(pts[:, 0] + pts[:, 1])],
                pts[np.argmin(pts[:, 1] - pts[:, 0])],
                pts[np.argmax(pts[:, 0] + pts[:, 1])],
                pts[np.argmax(pts[:, 1] - pts[:, 0])],
            ],
            dtype=np.float32,
        )
    )


def _grid_to_chess_rc(raw_r: int, raw_c: int, orientation: str) -> tuple[int, int]:
    """Chuyển chỉ số ô trên ảnh phẳng (raw_r: 0..7 trên->dưới, raw_c: 0..7 trái->phải)
    sang chỉ số chuẩn cờ vua (r: 0=hàng 8..7=hàng 1, c: 0=cột a..7=cột h).
    """
    if orientation == "white_bottom":
        return raw_r, raw_c
    if orientation == "white_top":
        return 7 - raw_r, 7 - raw_c
    if orientation == "white_left":
        # Quân Trắng ở cạnh trái (raw_c=0 là hàng 1, raw_c=7 là hàng 8; raw_r=0 là cột h, raw_r=7 là cột a)
        return 7 - raw_c, raw_r
    if orientation == "white_right":
        # Quân Trắng ở cạnh phải (raw_c=7 là hàng 1, raw_c=0 là hàng 8)
        return raw_c, 7 - raw_r
    return raw_r, raw_c


def _chess_rc_to_square(r: int, c: int) -> str:
    return f"{FILES[c]}{RANKS[r]}"


def _estimate_adaptive_foot_anchor(quad: np.ndarray) -> float:
    """Tự động ước lượng tỉ lệ điểm chân đế (y-anchor) từ hình học phối cảnh 4 góc bàn cờ (Chương 8):
    - Chụp thẳng đứng 90° (hình gần vuông, cạnh trên ≈ cạnh dưới) -> tâm đế gần giữa box (~0.66).
    - Chụp góc nghiêng chéo 35°–60° (hình thang thu hẹp) -> chân đế nằm sát đáy box (~0.78–0.84).
    """
    tl, tr, br, bl = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))
    avg_w = max(1.0, 0.5 * (w_top + w_bot))
    avg_h = max(1.0, 0.5 * (h_left + h_right))

    taper = min(w_top, w_bot) / max(w_top, w_bot, 1.0)
    aspect = min(avg_h / avg_w, avg_w / avg_h)

    # Điểm "thẳng đứng" (0 = rất nghiêng, 1 = thẳng đứng 90°)
    topdown_score = 0.55 * np.clip((taper - 0.72) / 0.24, 0.0, 1.0) + 0.45 * np.clip((aspect - 0.65) / 0.30, 0.0, 1.0)
    anchor = 0.82 - 0.16 * float(topdown_score)
    return float(np.clip(anchor, 0.64, 0.84))


def _measure_even_minus_odd_brightness(
    warped_bgr: np.ndarray,
    grid_bounds: tuple[int, int, int, int],
) -> float:
    """Đo độ chênh độ sáng (ô chẵn - ô lẻ) trên lưới 8x8 đã nắn phẳng.
    Theo chuẩn FIDE:
    - white_bottom / white_top: ô (0,0) là a8/h1 (Ô SÁNG) => even - odd > 0.
    - white_left / white_right: ô (0,0) là h8/a1 (Ô TỐI)  => even - odd < 0.
    """
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx0, gy0, gx1, gy1 = grid_bounds
    sw = max(4.0, (gx1 - gx0) / 8.0)
    sh = max(4.0, (gy1 - gy0) / 8.0)
    evens, odds = [], []
    for r in range(8):
        for c in range(8):
            x0 = int(gx0 + (c + 0.25) * sw)
            x1 = max(x0 + 1, int(gx0 + (c + 0.75) * sw))
            y0 = int(gy0 + (r + 0.25) * sh)
            y1 = max(y0 + 1, int(gy0 + (r + 0.75) * sh))
            val = float(np.median(gray[y0:y1, x0:x1]))
            (evens if (r + c) % 2 == 0 else odds).append(val)
    return float(np.median(evens)) - float(np.median(odds))


def _infer_orientation(
    raw_items: list[tuple[int, int, str]],
    even_minus_odd: float | None = None,
) -> str:
    """Tự suy luận hướng bàn cờ dựa vào vị trí trung bình của quân Trắng so với quân Đen,
    kết hợp kiểm tra chẵn/lẻ màu ô chuẩn FIDE (a1 tối, h1 sáng) khi tàn cuộc phân bố quân sát nhau.
    """
    white_pts = [(r, c) for r, c, f in raw_items if f.isupper()]
    black_pts = [(r, c) for r, c, f in raw_items if f.islower()]
    if not white_pts or not black_pts:
        if even_minus_odd is not None and even_minus_odd < -14.0:
            return "white_left"
        return "white_bottom"

    wr = float(np.mean([p[0] for p in white_pts]))
    wc = float(np.mean([p[1] for p in white_pts]))
    br = float(np.mean([p[0] for p in black_pts]))
    bc = float(np.mean([p[1] for p in black_pts]))

    dr = wr - br  # >0: trắng ở dưới, <0: trắng ở trên
    dc = wc - bc  # <0: trắng ở trái, >0: trắng ở phải

    # Nếu khoảng cách 2 phe ở 2 trục xấp xỉ nhau (tàn cuộc) và màu ô FIDE rõ ràng -> dùng màu ô FIDE khóa trục!
    if even_minus_odd is not None and abs(abs(dr) - abs(dc)) < 0.85:
        if even_minus_odd > 14.0:
            return "white_bottom" if dr >= 0 else "white_top"
        if even_minus_odd < -14.0:
            return "white_left" if dc <= 0 else "white_right"

    if abs(dr) >= abs(dc):
        return "white_bottom" if dr >= 0 else "white_top"
    return "white_left" if dc < 0 else "white_right"


def matrix_to_fen_placement(matrix: list[list[str | None]]) -> str:
    """Chuyển ma trận 8x8 sang phần placement của chuỗi FEN."""
    rows_fen = []
    for r in range(8):
        empty = 0
        parts = []
        for c in range(8):
            ch = matrix[r][c]
            if ch is None:
                empty += 1
            else:
                if empty > 0:
                    parts.append(str(empty))
                    empty = 0
                parts.append(ch)
        if empty > 0:
            parts.append(str(empty))
        rows_fen.append("".join(parts))
    return "/".join(rows_fen)


def _refine_mask_morphology(raw_poly: np.ndarray, img_shape: tuple[int, int]) -> np.ndarray:
    """Chương 6 (CT 6.4 Phép Đóng/Mở hình thái học): Làm sạch mặt nạ phân đoạn bàn cờ,
    lấp khuyết lõm và loại gai nhiễu ở cạnh trước khi rút 4 đỉnh góc.
    """
    h, w = img_shape
    if raw_poly is None or len(raw_poly) < 4:
        return raw_poly
    # Thu nhỏ mặt nạ về tối đa 640px để xử lý hình thái học cực nhanh (< 1 ms)
    scale = min(1.0, 640.0 / float(max(h, w)))
    sh, sw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    mask = np.zeros((sh, sw), dtype=np.uint8)
    scaled_poly = np.round(raw_poly * scale).astype(np.int32)
    cv2.fillPoly(mask, [scaled_poly], 255)

    k = max(3, int(round(min(sh, sw) * 0.015)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return raw_poly
    largest = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    return largest / float(scale)


def _checkerboard_grid_score(gray_f: np.ndarray, gx0: int, gy0: int, gx1: int, gy1: int) -> float:
    """Chấm điểm chất lượng lưới 8x8 dựa trên cấu trúc caro 64 ô chuẩn cờ vua:
    - Độ tương phản trung vị giữa 32 ô chẵn và 32 ô lẻ.
    - Tỉ lệ cặp ô kề nhau đổi dấu sáng <-> tối trên toàn bàn VÀ bắt buộc trên cả 4 hàng/cột biên ngoài
      (ngăn triệt để việc lưới trượt ra viền gỗ đồng màu hoặc co thành 7x8!).
    """
    h, w = gray_f.shape[:2]
    sw = (gx1 - gx0) / 8.0
    sh = (gy1 - gy0) / 8.0
    if sw < 20.0 or sh < 20.0:
        return 0.0

    vals = np.zeros((8, 8), dtype=np.float32)
    for r in range(8):
        y0 = max(0, int(round(gy0 + (r + 0.28) * sh)))
        y1 = min(h, max(y0 + 1, int(round(gy0 + (r + 0.72) * sh))))
        for c in range(8):
            x0 = max(0, int(round(gx0 + (c + 0.28) * sw)))
            x1 = min(w, max(x0 + 1, int(round(gx0 + (c + 0.72) * sw))))
            vals[r, c] = float(np.median(gray_f[y0:y1, x0:x1]))

    even_mask = ((np.arange(8)[:, None] + np.arange(8)[None, :]) % 2) == 0
    evens = vals[even_mask]
    odds = vals[~even_mask]
    med_e, med_o = float(np.median(evens)), float(np.median(odds))
    parity_diff = abs(med_e - med_o)

    sign = 1.0 if med_e > med_o else -1.0
    signed_h = (vals[:, :-1] - vals[:, 1:]) * sign * np.where(even_mask[:, :-1], 1.0, -1.0)
    signed_v = (vals[:-1, :] - vals[1:, :]) * sign * np.where(even_mask[:-1, :], 1.0, -1.0)
    consistency = 0.5 * (float(np.mean(signed_h > 10.0)) + float(np.mean(signed_v > 10.0)))

    # Kiểm tra riêng 4 hàng/cột biên ngoài (r=0, r=7, c=0, c=7): nếu trượt ra viền gỗ trơn -> điểm biên rơi về ~0!
    b_top = float(np.mean(signed_h[0, :] > 8.0))
    b_bot = float(np.mean(signed_h[7, :] > 8.0))
    b_left = float(np.mean(signed_v[:, 0] > 8.0))
    b_right = float(np.mean(signed_v[:, 7] > 8.0))
    border_min = min(b_top, b_bot, b_left, b_right)
    border_avg = 0.25 * (b_top + b_bot + b_left + b_right)

    intra_iqr = 0.5 * (
        float(np.percentile(evens, 75) - np.percentile(evens, 25))
        + float(np.percentile(odds, 75) - np.percentile(odds, 25))
    )
    return parity_diff * (0.25 + 0.45 * consistency + 0.20 * border_avg + 0.10 * border_min) - 0.15 * intra_iqr


def _estimate_hough_deskew_matrix(warped_bgr: np.ndarray, warp_size: int) -> np.ndarray | None:
    """Chương 7 (CT 7.5 — Biến đổi Hough góc tổng quát) + Chương 8 (Ma trận biến đổi 3x3):
    Phát hiện 2 họ đường lưới trội (theta_h, theta_v) gần vuông góc nhau. Nếu bàn cờ sau bước
    nắn thô từ YOLO-Seg vẫn bị xoay/nghiêng lệch > 2.5°, tạo ma trận H_deskew 3x3 nắn thẳng
    2 họ đường lưới về đúng trục 0° và 90°.
    """
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    med = float(np.median(blur))
    edges = cv2.Canny(blur, int(max(15, 0.55 * med)), int(min(255, max(50, 1.35 * med))))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=35, minLineLength=40, maxLineGap=15)
    if lines is None or len(lines) < 12:
        return None

    hist = np.zeros(180, dtype=np.float32)
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 35.0:
            continue
        ang = (np.degrees(np.arctan2(dy, dx)) + 180.0) % 180.0
        hist[int(round(ang)) % 180] += length

    ext = np.concatenate([hist[-6:], hist, hist[:6]])
    smooth = cv2.GaussianBlur(ext.reshape(1, -1), (9, 1), 2.0).ravel()[6:-6]

    best_pair: tuple[float, float] | None = None
    best_val = -1.0
    for a1 in range(180):
        v1 = float(smooth[a1])
        if v1 <= 0:
            continue
        for delta in range(65, 116):
            a2 = (a1 + delta) % 180
            v2 = float(smooth[a2])
            sc = min(v1, v2) + 0.35 * (v1 + v2)
            if sc > best_val:
                best_val = sc
                best_pair = (float(a1), float(a2))

    if best_pair is None:
        return None

    a1, a2 = best_pair
    if min(a1, 180.0 - a1) <= min(a2, 180.0 - a2):
        ah, av = a1, a2
    else:
        ah, av = a2, a1
    if ah > 90.0:
        ah -= 180.0

    skew = max(abs(ah), abs(av - 90.0))
    if skew < 2.5 or skew > 38.0:
        return None

    rad_h = np.radians(ah)
    rad_v = np.radians(av)
    uh = np.array([np.cos(rad_h), np.sin(rad_h)], dtype=np.float64)
    uv = np.array([np.cos(rad_v), np.sin(rad_v)], dtype=np.float64)
    if uv[1] < 0:
        uv = -uv

    B = np.column_stack([uh, uv])
    if abs(float(np.linalg.det(B))) < 0.5:
        return None

    # A = B^{-1} đưa các đường lưới nghiêng (uh, uv) về đúng trục chuẩn (1,0) và (0,1)
    A = np.linalg.inv(B)
    # Co nhẹ để không cắt góc bàn cờ khi xoay nắn thẳng
    scale = 0.86 if skew >= 12.0 else 0.94
    A *= scale
    cx = (warp_size - 1) * 0.5
    cy = (warp_size - 1) * 0.5

    T_to_origin = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_back = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    M = np.eye(3, dtype=np.float64)
    M[:2, :2] = A
    return T_back @ M @ T_to_origin


def detect_board_pure_xla(preprocessed_bgr: np.ndarray, warp_size: int = 800) -> tuple[np.ndarray, float] | None:
    """Nhận diện 4 góc bàn cờ THUẦN XỬ LÝ ẢNH (không dùng Model AI YOLO-Seg):
    Kết hợp các kỹ thuật kinh điển từ Giáo trình XLA:
    - Chiến lược 1 (Ch. 7 Canny/Adaptive Threshold + Ch. 6 Hình thái học + Contour 4 đỉnh):
      Tìm các tứ giác lớn trên ảnh (từ biên Canny, ngưỡng Otsu/Adaptive và biến thể dilated),
      nắn thử Homography và chấm điểm trực tiếp bằng cấu trúc caro 64 ô.
    - Chiến lược 2 (Ch. 7 Phát hiện góc nội bộ bàn cờ 7x7 / Bao lồi góc bàn cờ):
      Dùng `findChessboardCornersSB` (khi mặt bàn ít quân che) hoặc cụm giao điểm 2 họ đường thẳng Hough
      rồi ngoại suy ra đúng 4 góc ngoài của lưới 8x8.
    Trả về (quad_4x2, normalized_confidence) có điểm caro 64 ô cao nhất.
    """
    h, w = preprocessed_bgr.shape[:2]
    img_area = float(h * w)
    gray = cv2.cvtColor(preprocessed_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    candidate_quads: list[np.ndarray] = []

    # --- Chiến lược 1: Tìm tứ giác từ đa bản đồ biên (Canny đa ngưỡng + Adaptive Threshold + Morphology) ---
    med = float(np.median(blur))
    edge_maps: list[np.ndarray] = [
        cv2.Canny(blur, int(max(15, 0.45 * med)), int(min(255, max(50, 1.25 * med)))),
        cv2.Canny(blur, 30, 110),
        cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 7),
    ]
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    for emap in edge_maps:
        closed = cv2.morphologyEx(emap, cv2.MORPH_CLOSE, k_close, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:14]
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 0.06 * img_area or area > 0.98 * img_area:
                continue
            q = _hull_to_quad(cnt.reshape(-1, 2))
            if q is not None and cv2.isContourConvex(q.reshape(-1, 1, 2)):
                candidate_quads.append(q)

    # --- Chiến lược 2: Tìm trực tiếp lưới 7x7 góc giao nội bộ bàn cờ (chuẩn XLA khi ít quân che) ---
    scale_sb = min(1.0, 900.0 / float(max(h, w)))
    small_g = cv2.resize(gray, (max(32, int(w * scale_sb)), max(32, int(h * scale_sb)))) if scale_sb < 1.0 else gray
    try:
        found_sb, corners_sb = cv2.findChessboardCornersSB(small_g, (7, 7), cv2.CALIB_CB_EXHAUSTIVE)
        if found_sb and corners_sb is not None and len(corners_sb) == 49:
            pts7 = (corners_sb.reshape(7, 7, 2) / scale_sb).astype(np.float32)
            # Ngoại suy từ 4 góc lưới nội bộ 7x7 (tọa độ [1..7]) ra 4 góc ngoài lưới 8x8 ([0..8]) bằng Homography!
            src7 = np.array([pts7[0, 0], pts7[0, 6], pts7[6, 6], pts7[6, 0]], dtype=np.float32)
            dst7 = np.array([[1.0, 1.0], [7.0, 1.0], [7.0, 7.0], [1.0, 7.0]], dtype=np.float32)
            H_7to8 = cv2.getPerspectiveTransform(dst7, src7)
            outer_grid = np.array([[0.0, 0.0], [8.0, 0.0], [8.0, 8.0], [0.0, 8.0]], dtype=np.float32).reshape(-1, 1, 2)
            outer_pts = cv2.perspectiveTransform(outer_grid, H_7to8).reshape(4, 2)
            outer_pts[:, 0] = np.clip(outer_pts[:, 0], 0, w - 1)
            outer_pts[:, 1] = np.clip(outer_pts[:, 1], 0, h - 1)
            q_sb = order_corners(outer_pts)
            if cv2.isContourConvex(q_sb.reshape(-1, 1, 2)):
                candidate_quads.append(q_sb)
    except cv2.error:
        pass

    # --- Chiến lược 3: Cụm đoạn thẳng Hough tổng quát -> tìm bao tứ giác vùng giao cắt lưới ---
    edges_h = cv2.Canny(blur, int(max(15, 0.55 * med)), int(min(255, max(55, 1.35 * med))))
    h_lines = cv2.HoughLinesP(edges_h, 1, np.pi / 180.0, threshold=50, minLineLength=max(40, int(min(h, w) * 0.10)), maxLineGap=18)
    if h_lines is not None and len(h_lines) >= 12:
        segs = h_lines.reshape(-1, 4).astype(np.float32)
        # Lấy các điểm đầu/cuối của các đoạn dài thuộc 2 họ góc vuông góc nổi bật nhất
        angs = (np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) + 180.0) % 180.0
        lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
        hist = np.zeros(180, dtype=np.float32)
        for a, l in zip(angs, lens):
            hist[int(round(a)) % 180] += l
        ext = np.concatenate([hist[-6:], hist, hist[:6]])
        sm = cv2.GaussianBlur(ext.reshape(1, -1), (9, 1), 2.0).ravel()[6:-6]
        best_p, best_v = None, -1.0
        for a1 in range(180):
            for d in range(60, 121):
                a2 = (a1 + d) % 180
                sc = min(float(sm[a1]), float(sm[a2])) + 0.3 * (float(sm[a1]) + float(sm[a2]))
                if sc > best_v:
                    best_v = sc
                    best_p = (a1, a2)
        if best_p is not None:
            def _ang_dist(a: np.ndarray, target: float) -> np.ndarray:
                diff = np.abs(a - target)
                return np.minimum(diff, 180.0 - diff)

            keep_mask = (_ang_dist(angs, best_p[0]) <= 12.0) | (_ang_dist(angs, best_p[1]) <= 12.0)
            pts_cloud = np.vstack([segs[keep_mask, :2], segs[keep_mask, 2:4]])
            if len(pts_cloud) >= 16:
                # Lọc outlier bằng phân vị [3%..97%] trước khi dựng tứ giác lồi
                cx_m, cy_m = np.median(pts_cloud[:, 0]), np.median(pts_cloud[:, 1])
                dists = np.hypot(pts_cloud[:, 0] - cx_m, pts_cloud[:, 1] - cy_m)
                inliers = pts_cloud[dists <= np.percentile(dists, 94)]
                if len(inliers) >= 8:
                    q_h = _hull_to_quad(inliers)
                    if q_h is not None and cv2.isContourConvex(q_h.reshape(-1, 1, 2)):
                        candidate_quads.append(q_h)

    # --- Chiến lược 4 (ChESS X-Corner Clustering + Hough đa kênh ROI): hoạt động cả khi quân cờ che đứt viền ngoài! ---
    try:
        candidate_quads.extend(propose_quads_from_chess_xcorners(preprocessed_bgr, _hull_to_quad))
    except Exception:
        pass

    if not candidate_quads:
        return None

    # Loại trùng ứng viên gần nhau & chấm điểm caro 64 ô trên ảnh nắn thử (240x240 cho siêu nhanh)
    eval_sz = 240
    dst_eval = np.array([[0, 0], [eval_sz - 1, 0], [eval_sz - 1, eval_sz - 1], [0, eval_sz - 1]], dtype=np.float32)
    unique_quads: list[np.ndarray] = []
    for q in candidate_quads:
        if all(float(np.mean(np.linalg.norm(q - uq, axis=1))) > 16.0 for uq in unique_quads):
            unique_quads.append(q)

    best_quad: np.ndarray | None = None
    best_score = -1.0
    m6 = int(round(eval_sz * 0.06))
    m12 = int(round(eval_sz * 0.12))
    for q in unique_quads:
        area_frac = float(cv2.contourArea(q)) / img_area
        if area_frac < 0.05:
            continue
        H_ev = cv2.getPerspectiveTransform(q, dst_eval)
        w_ev = cv2.warpPerspective(gray, H_ev, (eval_sz, eval_sz), flags=cv2.INTER_LINEAR).astype(np.float32)
        # Kiểm tra khung sát biên, cắt viền 6% và 12% (ứng với bàn cờ có viền gỗ dày hoặc mở rộng từ cụm X-corner)
        sc = max(
            _checkerboard_grid_score(w_ev, 0, 0, eval_sz - 1, eval_sz - 1),
            _checkerboard_grid_score(w_ev, m6, m6, eval_sz - 1 - m6, eval_sz - 1 - m6),
            _checkerboard_grid_score(w_ev, m12, m12, eval_sz - 1 - m12, eval_sz - 1 - m12),
        )
        if sc > best_score:
            best_score = sc
            best_quad = q

    if best_quad is None or best_score < 14.0:
        return None

    # Quy đổi điểm caro [14..110] sang độ tin cậy trực quan [0.50..0.98]
    pseudo_conf = float(np.clip(0.50 + (best_score - 14.0) / 110.0 * 0.48, 0.50, 0.98))
    return best_quad, pseudo_conf


def auto_detect_grid_bounds_hough(
    warped_bgr: np.ndarray,
) -> tuple[tuple[int, int, int, int], int, int, bool, np.ndarray]:
    """Chương 7 (CT 7.3 Auto-Canny + CT 7.5 Biến đổi Hough xác suất HoughLinesP)
    kết hợp Chương 3 (CT 3.7 Gradient Sobel) + Kiểm định cấu trúc caro 64 ô:
    Tìm chính xác khung lưới 8x8 thật [x0, y0, x1, y1] (chống cắt nhầm thành 7x8 và tự bỏ viền/bàn phím ngoài).
    """
    h, w = warped_bgr.shape[:2]
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # CT 7.3: Canny tự chọn 2 ngưỡng dựa trên trung vị mức xám của ảnh
    med = float(np.median(blur))
    low = int(max(15, 0.55 * med))
    high = int(min(255, max(low + 30, 1.35 * med)))
    edges = cv2.Canny(blur, low, high)

    edges_vis = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    # CT 7.5: Biến đổi Hough xác suất tìm các đoạn thẳng dọc và ngang của lưới ô cờ
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=35, minLineLength=32, maxLineGap=16)
    hist_x = np.zeros(w, dtype=np.float32)
    hist_y = np.zeros(h, dtype=np.float32)
    v_cnt, h_cnt = 0, 0
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
            dx, dy = abs(ix2 - ix1), abs(iy2 - iy1)
            length = float(np.hypot(dx, dy))
            if dx <= 6 and dy >= 28:
                xm = int(round(0.5 * (ix1 + ix2)))
                if 0 <= xm < w:
                    hist_x[xm] += length
                    v_cnt += 1
                    cv2.line(edges_vis, (ix1, iy1), (ix2, iy2), (255, 220, 0), 2)
            elif dy <= 6 and dx >= 28:
                ym = int(round(0.5 * (iy1 + iy2)))
                if 0 <= ym < h:
                    hist_y[ym] += length
                    h_cnt += 1
                    cv2.line(edges_vis, (ix1, iy1), (ix2, iy2), (255, 80, 220), 2)

    if v_cnt < 5 or h_cnt < 5:
        return (0, 0, w - 1, h - 1), v_cnt, h_cnt, False, edges_vis

    # Kết hợp thêm độ lớn Gradient Sobel (CT 3.7 & CT 7.1)
    gx = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
    gy = np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)
    if hist_x.max() > 0:
        hist_x /= hist_x.max()
    if hist_y.max() > 0:
        hist_y /= hist_y.max()
    if gx.max() > 0:
        gx /= gx.max()
    if gy.max() > 0:
        gy /= gy.max()

    sig_x = cv2.GaussianBlur((0.62 * hist_x + 0.38 * gx).reshape(1, -1), (11, 1), 2.5).ravel()
    sig_y = cv2.GaussianBlur((0.62 * hist_y + 0.38 * gy).reshape(1, -1), (11, 1), 2.5).ravel()

    def _top_1d_cands(sig: np.ndarray, size: int, top_k: int = 10) -> list[tuple[float, int, int]]:
        max_m = int(size * 0.15)
        cands: list[tuple[float, int, int]] = []
        for a in range(0, max_m + 1, 2):
            for b in range(size - max_m - 1, size, 2):
                if (b - a) < size * 0.70:
                    continue
                idx = np.clip(np.round(np.linspace(a, b, 9)).astype(int), 0, size - 1)
                sc = float(sig[idx[1:8]].sum() + 0.75 * (sig[idx[0]] + sig[idx[8]]))
                cands.append((sc, a, b))
        cands.sort(key=lambda x: x[0], reverse=True)
        picked: list[tuple[float, int, int]] = []
        for sc, a, b in cands:
            if all(abs(a - pa) > 12 or abs(b - pb) > 12 for _, pa, pb in picked):
                picked.append((sc, a, b))
                if len(picked) >= top_k:
                    break
        full_idx = np.clip(np.round(np.linspace(0, size - 1, 9)).astype(int), 0, size - 1)
        picked.append((float(sig[full_idx[1:8]].sum() + 0.75 * (sig[full_idx[0]] + sig[full_idx[8]])), 0, size - 1))
        return picked

    x_cands = _top_1d_cands(sig_x, w)
    y_cands = _top_1d_cands(sig_y, h)
    max_xe = max((c[0] for c in x_cands), default=1.0) or 1.0
    max_ye = max((c[0] for c in y_cands), default=1.0) or 1.0

    best_total = -1e9
    best_bounds = (0, 0, w - 1, h - 1)
    for xe, a_x, b_x in x_cands:
        sw = (b_x - a_x) / 8.0
        for ye, a_y, b_y in y_cands:
            sh = (b_y - a_y) / 8.0
            sq_ratio = min(sw, sh) / max(sw, sh, 1.0)
            if sq_ratio < 0.78:
                continue
            parity_sc = _checkerboard_grid_score(gray_f, a_x, a_y, b_x, b_y)
            edge_norm = 0.5 * (xe / max_xe + ye / max_ye)
            sym_pen = (abs(a_x - (w - 1 - b_x)) + abs(a_y - (h - 1 - b_y))) / float(w + h)
            total = parity_sc + 58.0 * edge_norm + 16.0 * sq_ratio - 26.0 * sym_pen
            if total > best_total:
                best_total = total
                best_bounds = (a_x, a_y, b_x, b_y)

    gx0, gy0, gx1, gy1 = best_bounds
    cv2.rectangle(edges_vis, (gx0, gy0), (gx1, gy1), (0, 255, 100), 3)
    for k in range(1, 8):
        xk = int(round(gx0 + k * (gx1 - gx0) / 8.0))
        yk = int(round(gy0 + k * (gy1 - gy0) / 8.0))
        cv2.line(edges_vis, (xk, gy0), (xk, gy1), (0, 255, 100), 1)
        cv2.line(edges_vis, (gx0, yk), (gx1, yk), (0, 255, 100), 1)

    return best_bounds, v_cnt, h_cnt, True, edges_vis


def project_point_homogeneous(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Chương 8 (Mục 8.3.2, Công thức 8.5): Chiếu điểm (x, y) bằng tọa độ thuần nhất 3x3:
    [u', v', s]^T = H @ [x, y, 1]^T  =>  (u, v) = (u'/s, v'/s).
    """
    vec = H @ np.array([x, y, 1.0], dtype=np.float64)
    s = float(vec[2]) if abs(float(vec[2])) > 1e-9 else 1e-9
    return float(vec[0] / s), float(vec[1] / s)


def _checkerboard_parity_contrast(
    warped_bgr: np.ndarray,
    grid_bounds: tuple[int, int, int, int],
) -> float:
    """Đo độ tương phản giữa 32 ô chẵn và 32 ô lẻ trên ảnh đã nắn phẳng để chặn nhận nhầm ảnh không có bàn cờ."""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx0, gy0, gx1, gy1 = grid_bounds
    sw = max(4.0, (gx1 - gx0) / 8.0)
    sh = max(4.0, (gy1 - gy0) / 8.0)
    evens, odds = [], []
    for r in range(8):
        for c in range(8):
            x0 = int(gx0 + (c + 0.25) * sw)
            x1 = max(x0 + 1, int(gx0 + (c + 0.75) * sw))
            y0 = int(gy0 + (r + 0.25) * sh)
            y1 = max(y0 + 1, int(gy0 + (r + 0.75) * sh))
            val = float(np.median(gray[y0:y1, x0:x1]))
            (evens if (r + c) % 2 == 0 else odds).append(val)
    return abs(float(np.median(evens)) - float(np.median(odds)))


def _check_suspected_missing_pieces(
    warped_bgr: np.ndarray,
    grid_bounds: tuple[int, int, int, int],
    orientation: str,
    piece_map: dict[str, str],
    report: ErrorReport,
) -> list[str]:
    """Hậu kiểm độc lập Ô có quân vs Ô trống (học từ kiến trúc 2 giai đoạn của ChessCog):
    Kết hợp 3 đặc trưng XLA trên từng ô 8x8: mật độ biên Canny (Ch. 7), độ lệch chuẩn kết cấu
    và độ lệch màu trung vị LAB (Ch. 5) so với nền các ô trống cùng màu (chẵn/lẻ).
    Loại bỏ nhiễu chữ/logo in phẳng ở góc bàn cờ và chỉ gắn W_MISSING_PIECE_SUSPECTED khi
    cả 3 đặc trưng cùng chỉ ra có vật thể 3D thực sự trên ô bị YOLO bỏ sót.
    """
    if len(piece_map) >= 32:
        return []

    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 45, 130)

    gx0, gy0, gx1, gy1 = grid_bounds
    sw = max(8.0, (gx1 - gx0) / 8.0)
    sh = max(8.0, (gy1 - gy0) / 8.0)

    empty_feats: dict[int, list[tuple[str, float, float, np.ndarray]]] = {0: [], 1: []}
    occ_edges: list[float] = []

    for raw_r in range(8):
        for raw_c in range(8):
            cr, cc = _grid_to_chess_rc(raw_r, raw_c, orientation)
            sq = _chess_rc_to_square(cr, cc)
            x0 = int(round(gx0 + (raw_c + 0.24) * sw))
            x1 = max(x0 + 2, int(round(gx0 + (raw_c + 0.76) * sw)))
            y0 = int(round(gy0 + (raw_r + 0.24) * sh))
            y1 = max(y0 + 2, int(round(gy0 + (raw_r + 0.76) * sh)))
            patch_g = gray[y0:y1, x0:x1]
            patch_e = edges[y0:y1, x0:x1]
            patch_l = lab[y0:y1, x0:x1]
            if patch_g.size == 0:
                continue
            edge_d = float((patch_e > 0).mean())
            std_v = float(patch_g.std())
            med_lab = np.median(patch_l.reshape(-1, 3), axis=0)
            if sq in piece_map:
                occ_edges.append(edge_d)
            else:
                empty_feats[(raw_r + raw_c) % 2].append((sq, edge_d, std_v, med_lab))

    occ_edge_ref = float(np.percentile(occ_edges, 25)) if len(occ_edges) >= 4 else 0.14

    suspected: list[str] = []
    for parity in (0, 1):
        items = empty_feats[parity]
        if len(items) < 4:
            continue
        ed_arr = np.array([it[1] for it in items], dtype=np.float32)
        sd_arr = np.array([it[2] for it in items], dtype=np.float32)
        lab_arr = np.array([it[3] for it in items], dtype=np.float32)
        bg_med_lab = np.median(lab_arr, axis=0)
        lab_dists = np.linalg.norm(lab_arr - bg_med_lab, axis=1)

        med_e = float(np.median(ed_arr))
        mad_e = float(np.median(np.abs(ed_arr - med_e)))
        med_s = float(np.median(sd_arr))
        mad_s = float(np.median(np.abs(sd_arr - med_s)))
        med_d = float(np.median(lab_dists))
        mad_d = float(np.median(np.abs(lab_dists - med_d)))

        edge_thresh = max(0.11, min(0.24, occ_edge_ref * 0.78), med_e + max(0.075, 4.5 * mad_e))
        std_thresh = max(24.0, med_s + max(16.0, 4.5 * mad_s))
        lab_thresh = max(28.0, med_d + max(18.0, 4.0 * mad_d))

        for (sq, ed, sd, _), ldist in zip(items, lab_dists):
            if ed >= edge_thresh and sd >= std_thresh and float(ldist) >= lab_thresh:
                suspected.append(sq)

    if len(suspected) > 8:
        return []

    for sq in sorted(suspected):
        report.add_warning(
            "W_MISSING_PIECE_SUSPECTED",
            f"Nghi ngờ bỏ sót quân cờ tại ô {sq}",
            f"Kiểm tra độc lập (biên Canny + độ lệch màu LAB) cho thấy ô {sq} có dấu hiệu vật thể 3D dù AI không vẽ khung quân.",
            square=sq,
            suggestion="Bấm trực tiếp vào ô này trên bàn cờ 2D để đối chiếu và bổ sung quân nếu AI nhận sót.",
        )
    return sorted(suspected)


def compute_square_diff_map(
    warped_before: np.ndarray,
    bounds_before: tuple[int, int, int, int],
    warped_after: np.ndarray,
    bounds_after: tuple[int, int, int, int],
    orientation: str,
    orig_before: np.ndarray | None = None,
    orig_after: np.ndarray | None = None,
    homography_total_before: list[list[float]] | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    """Chương 2 (CT 2.19 — Phép trừ ảnh cv2.absdiff) + Chương 8 (Đăng ký ảnh ORB + RANSAC Homography):
    1. Nếu có 2 ảnh gốc (orig_before, orig_after), dùng ORB + RANSAC tìm ma trận Homography H_2to1
       khóa chặt Ảnh 2 vào đúng hệ tọa độ pixel của Ảnh 1 rồi cùng nắn qua H_total của Ảnh 1 ->
       triệt tiêu gần như hoàn toàn sai lệch rung tay/khác góc chụp giữa 2 khung hình!
    2. Tính sai khác màu LAB theo từng ô trên 64 ô để tách rõ ô thay đổi vật lý thật vs ô đứng yên.
    """
    def _crop_inner_640(img: np.ndarray, bounds: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = bounds
        h, w = img.shape[:2]
        x0, y0 = max(0, min(w - 2, x0)), max(0, min(h - 2, y0))
        x1, y1 = max(x0 + 1, min(w, x1)), max(y0 + 1, min(h, y1))
        return cv2.resize(img[y0:y1, x0:x1], (640, 640), interpolation=cv2.INTER_AREA)

    b1 = _crop_inner_640(warped_before, bounds_before)
    b2 = _crop_inner_640(warped_after, bounds_after)

    # Thử đăng ký trực tiếp Ảnh 2 -> Ảnh 1 bằng đặc trưng ORB + RANSAC Homography (Ch. 8)
    registered_ok = False
    if orig_before is not None and orig_after is not None and homography_total_before is not None:
        try:
            g1 = cv2.cvtColor(orig_before, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(orig_after, cv2.COLOR_BGR2GRAY)
            orb = cv2.ORB_create(2500)
            kp1, des1 = orb.detectAndCompute(g1, None)
            kp2, des2 = orb.detectAndCompute(g2, None)
            if des1 is not None and des2 is not None and len(kp1) >= 30 and len(kp2) >= 30:
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:350]
                if len(matches) >= 30:
                    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                    H_2to1, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 4.0)
                    inliers = int(mask.sum()) if mask is not None else 0
                    if H_2to1 is not None and inliers >= 35:
                        S = np.diag([80.0, 80.0, 1.0])
                        H_to_640 = S @ np.asarray(homography_total_before, dtype=np.float64)
                        b1_reg = cv2.warpPerspective(orig_before, H_to_640, (640, 640), flags=cv2.INTER_CUBIC)
                        b2_reg = cv2.warpPerspective(
                            orig_after, H_to_640 @ H_2to1.astype(np.float64), (640, 640), flags=cv2.INTER_CUBIC
                        )
                        # Kiểm tra ảnh đã đăng ký không bị đen rỗng (>85% pixel hợp lệ)
                        if float((b2_reg.sum(axis=2) > 5).mean()) > 0.85:
                            b1, b2 = b1_reg, b2_reg
                            registered_ok = True
        except cv2.error:
            registered_ok = False

    # Nếu không đăng ký được từ ảnh gốc, tinh chỉnh dịch chuyển nhẹ trực tiếp giữa b2 -> b1 bằng ORB
    if not registered_ok:
        try:
            gb1, gb2 = cv2.cvtColor(b1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b2, cv2.COLOR_BGR2GRAY)
            orb = cv2.ORB_create(1200)
            kp1, des1 = orb.detectAndCompute(gb1, None)
            kp2, des2 = orb.detectAndCompute(gb2, None)
            if des1 is not None and des2 is not None and len(kp1) >= 20 and len(kp2) >= 20:
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:200]
                if len(matches) >= 20:
                    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                    H_w, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 4.0)
                    if H_w is not None and mask is not None and int(mask.sum()) >= 25:
                        b2_cand = cv2.warpPerspective(b2, H_w, (640, 640), flags=cv2.INTER_CUBIC)
                        if float((b2_cand.sum(axis=2) > 5).mean()) > 0.85:
                            b2 = b2_cand
        except cv2.error:
            pass

    # Chuẩn hóa sáng nhẹ kênh L (LAB) để bền với thay đổi phơi sáng nhỏ giữa 2 lần chụp
    lab1 = cv2.GaussianBlur(cv2.cvtColor(b1, cv2.COLOR_BGR2LAB), (5, 5), 0).astype(np.float32)
    lab2 = cv2.GaussianBlur(cv2.cvtColor(b2, cv2.COLOR_BGR2LAB), (5, 5), 0).astype(np.float32)
    l1, l2 = lab1[:, :, 0], lab2[:, :, 0]
    lab2[:, :, 0] = np.clip((l2 - float(l2.mean())) * (float(l1.std()) / (float(l2.std()) + 1e-5)) + float(l1.mean()), 0, 255)

    diff_map = np.linalg.norm(lab1 - lab2, axis=2)

    scores: dict[str, float] = {}
    step = 80
    for raw_r in range(8):
        for raw_c in range(8):
            cr, cc = _grid_to_chess_rc(raw_r, raw_c, orientation)
            sq = _chess_rc_to_square(cr, cc)
            y0, y1 = raw_r * step + 12, (raw_r + 1) * step - 12
            x0, x1 = raw_c * step + 12, (raw_c + 1) * step - 12
            patch = diff_map[y0:y1, x0:x1]
            score = 0.50 * float(patch.mean()) + 0.50 * float(np.percentile(patch, 90))
            scores[sq] = round(score, 2)

    diff_u8 = np.clip(diff_map * 2.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(cv2.normalize(diff_u8, None, 0, 255, cv2.NORM_MINMAX), cv2.COLORMAP_INFERNO)
    vis = cv2.addWeighted(b2, 0.42, heat, 0.58, 0)
    max_s = max(scores.values()) if scores else 1.0
    top_thresh = max(24.0, 0.52 * max_s)
    for raw_r in range(8):
        for raw_c in range(8):
            cr, cc = _grid_to_chess_rc(raw_r, raw_c, orientation)
            sq = _chess_rc_to_square(cr, cc)
            x0, y0 = raw_c * step, raw_r * step
            cv2.rectangle(vis, (x0, y0), (x0 + step, y0 + step), (120, 140, 160), 1)
            if scores[sq] >= top_thresh:
                cv2.rectangle(vis, (x0 + 2, y0 + 2), (x0 + step - 2, y0 + step - 2), (0, 255, 255), 3)
            cv2.putText(vis, sq, (x0 + 5, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, sq, (x0 + 5, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    return scores, vis


def _class_agnostic_nms_boxes(
    boxes_xyxy: np.ndarray,
    confs: np.ndarray,
    cls_ids: np.ndarray,
    iou_thresh: float = 0.48,
) -> list[int]:
    """Lọc trùng các khung box khác class đè lên cùng 1 quân cờ (đặc biệt cần thiết cho YOLO26 NMS-free)."""
    if len(boxes_xyxy) == 0:
        return []
    order = np.argsort(-confs)
    keep: list[int] = []
    for idx in order:
        b1 = boxes_xyxy[idx]
        a1 = max(0.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        suppressed = False
        for k in keep:
            b2 = boxes_xyxy[k]
            ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
            ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            a2 = max(0.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
            union = a1 + a2 - inter
            if union > 0 and (inter / union) >= iou_thresh:
                suppressed = True
                break
        if not suppressed:
            keep.append(int(idx))
    return keep


def _reclassify_teams_kmeans_lab(
    image_bgr: np.ndarray,
    on_board_dets: list[DetectedPiece],
    mode: str,
    report: ErrorReport,
) -> bool:
    """Phân tách lại 2 phe (Trắng vs Đen) bằng K-Means trên không gian màu LAB.

    Hữu ích cho các bộ cờ có màu không phải đen-trắng tiêu chuẩn (vd: Vàng đồng vs Bạc,
    Nâu gỗ vs Kem, Đỏ vs Trắng) hoặc khi model nhầm quân kem vàng sang phe Đen.
    """
    if mode == "model" or len(on_board_dets) < 2:
        return False

    white_cnt = sum(1 for d in on_board_dets if d.fen_char.isupper())
    black_cnt = len(on_board_dets) - white_cnt

    if mode == "auto":
        if len(on_board_dets) < 4:
            return False
        dominant_ratio = max(white_cnt, black_cnt) / float(len(on_board_dets))
        # Kích hoạt nếu gom >= 95% về 1 màu (vd Vàng-Bạc) hoặc >= 10 quân mà lệch >= 72% (vd quân kem bị đoán thành Đen)
        is_severe_imbalance = dominant_ratio >= 0.95 or (len(on_board_dets) >= 10 and dominant_ratio >= 0.72)
        if not is_severe_imbalance:
            return False

    lab_img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab_img.shape[:2]
    feats = []
    for d in on_board_dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d.bbox]
        bw, bh = max(4, x2 - x1), max(4, y2 - y1)
        cx1 = max(0, min(w - 1, x1 + int(0.25 * bw)))
        cx2 = max(cx1 + 1, min(w, x2 - int(0.25 * bw)))
        cy1 = max(0, min(h - 1, y1 + int(0.20 * bh)))
        cy2 = max(cy1 + 1, min(h, y2 - int(0.20 * bh)))
        patch = lab_img[cy1:cy2, cx1:cx2]
        feats.append(np.median(patch.reshape(-1, 3), axis=0))

    feats_arr = np.asarray(feats, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centers = cv2.kmeans(feats_arr, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)

    diff = centers[0] - centers[1]
    weighted_dist = float(np.sqrt(diff[0] ** 2 + 2.5 * (diff[1] ** 2 + diff[2] ** 2)))
    min_dist = 22.0 if (mode == "auto" and max(white_cnt, black_cnt) / len(on_board_dets) >= 0.95) else (38.0 if mode == "auto" else 14.0)
    if weighted_dist < min_dist:
        return False

    def _dist_to_neutral_white(c: np.ndarray) -> float:
        return float(np.sqrt((c[0] - 240.0) ** 2 + 2.5 * ((c[1] - 128.0) ** 2 + (c[2] - 128.0) ** 2)))

    white_cluster = 0 if _dist_to_neutral_white(centers[0]) < _dist_to_neutral_white(centers[1]) else 1

    for d, lbl in zip(on_board_dets, labels.flatten()):
        is_white = int(lbl) == white_cluster
        base = d.fen_char.lower()
        new_fen = base.upper() if is_white else base
        if new_fen != d.fen_char:
            d.fen_char = new_fen
            d.vi_name = FEN_TO_VI[new_fen]
            piece_suffix = d.class_name.split("-", 1)[1] if "-" in d.class_name else d.class_name
            d.class_name = f"{'white' if is_white else 'black'}-{piece_suffix}"

    # Đã tự động phân tách 2 phe theo K-Means LAB (không spam thông báo nhẹ lên khung cảnh báo)
    return True


def _validate_piece_sanity(piece_map: dict[str, str], report: ErrorReport) -> None:
    """Kiểm tra tính hợp lý cơ bản của tập quân cờ nhận diện được."""
    counts: dict[str, int] = {}
    for sq, ch in piece_map.items():
        counts[ch] = counts.get(ch, 0) + 1
        if ch in ("P", "p") and sq[1] in ("1", "8"):
            report.add_warning(
                "W_BOARD_STATE_INVALID",
                "Tốt đứng ở hàng cuối bất thường",
                f"Phát hiện {FEN_TO_VI[ch]} tại ô {sq} (Tốt không thể đứng ở hàng 1 hoặc hàng 8).",
                square=sq,
                suggestion="Kiểm tra xem quân này có bị nhận nhầm (vd: Tượng/Hậu) hoặc bàn cờ bị chọn sai hướng hay không.",
            )

    if len(piece_map) == 0:
        report.add_warning(
            "W_NO_PIECES",
            "Không phát hiện quân cờ nào trên bàn",
            "Bàn cờ trống hoặc độ tin cậy quân cờ dưới ngưỡng lọc.",
            suggestion="Thử giảm ngưỡng tin cậy quân cờ hoặc kiểm tra ánh sáng.",
        )
        return

    for king_char, side_vi in (("K", "Trắng"), ("k", "Đen")):
        k_cnt = counts.get(king_char, 0)
        if k_cnt > 1:
            report.add_warning(
                "W_BOARD_STATE_INVALID",
                f"Phát hiện nhiều hơn 1 Vua {side_vi}",
                f"Hệ thống nhận diện thấy {k_cnt} quân Vua {side_vi} (thường do nhận nhầm Hậu thành Vua).",
                suggestion="Sử dụng tính năng Sửa tay trên bàn cờ 2D để chỉnh lại quân bị nhận nhầm.",
            )

    white_total = sum(v for k, v in counts.items() if k.isupper())
    black_total = sum(v for k, v in counts.items() if k.islower())
    if white_total > 16:
        report.add_warning(
            "W_BOARD_STATE_INVALID",
            "Số lượng quân Trắng vượt quá 16",
            f"Phát hiện {white_total} quân Trắng trên bàn cờ (tối đa hợp lệ là 16).",
            suggestion="Tăng ngưỡng confidence quân cờ hoặc bấm sửa tay trực tiếp trên bàn cờ 2D.",
        )
    if black_total > 16:
        report.add_warning(
            "W_BOARD_STATE_INVALID",
            "Số lượng quân Đen vượt quá 16",
            f"Phát hiện {black_total} quân Đen trên bàn cờ (tối đa hợp lệ là 16).",
            suggestion="Tăng ngưỡng confidence quân cờ hoặc bấm sửa tay trực tiếp trên bàn cờ 2D.",
        )


def _draw_warped_with_pieces(
    warped_bgr: np.ndarray,
    detections: list[DetectedPiece],
    grid_bounds: tuple[int, int, int, int],
    orientation: str,
) -> np.ndarray:
    vis = warped_bgr.copy()
    x0, y0, x1, y1 = grid_bounds
    step_x = max(8.0, (x1 - x0) / 8.0)
    step_y = max(8.0, (y1 - y0) / 8.0)

    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 180), 3)
    for i in range(1, 8):
        xi = int(round(x0 + i * step_x))
        yi = int(round(y0 + i * step_y))
        cv2.line(vis, (xi, y0), (xi, y1), (0, 255, 180), 2)
        cv2.line(vis, (x0, yi), (x1, yi), (0, 255, 180), 2)

    # Coordinate labels on every square matching the chosen orientation
    for raw_r in range(8):
        for raw_c in range(8):
            cr, cc = _grid_to_chess_rc(raw_r, raw_c, orientation)
            sq = _chess_rc_to_square(cr, cc)
            tx = int(round(x0 + (raw_c + 0.06) * step_x))
            ty = int(round(y0 + (raw_r + 0.24) * step_y))
            cv2.putText(vis, sq, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, sq, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)

    # Draw projected foot points + piece labels
    for d in detections:
        if not d.on_board:
            continue
        wx, wy = int(round(d.foot_warped[0])), int(round(d.foot_warped[1]))
        col = (255, 255, 255) if d.fen_char.isupper() else (40, 220, 120)
        cv2.circle(vis, (wx, wy), 7, col, -1)
        cv2.circle(vis, (wx, wy), 8, (0, 0, 0), 2)
        label = f"{d.fen_char}:{int(round(d.confidence * 100))}%"
        cv2.putText(vis, label, (wx - 24, wy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (wx - 24, wy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    return vis


class ChessVisionPipeline:
    """Pipeline kết hợp Model 1 (YOLO-Pose 4 góc / YOLO-Seg bàn cờ) + Model 2 (Ensemble YOLO26s quân cờ)."""

    def __init__(
        self,
        board_model_path: str | Path,
        piece_model_path: str | Path,
        aux_piece_model_path: str | Path | None = None,
        fallback_board_model_path: str | Path | None = None,
    ) -> None:
        self.board_model_path = Path(board_model_path)
        self.piece_model_path = Path(piece_model_path)
        self.aux_piece_model_path = Path(aux_piece_model_path) if aux_piece_model_path else None
        self.fallback_board_model_path = Path(fallback_board_model_path) if fallback_board_model_path else None
        if not self.board_model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy Model 1 (bàn cờ): {self.board_model_path}")
        if not self.piece_model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy Model 2 (quân cờ): {self.piece_model_path}")

        self.board_model = YOLO(str(self.board_model_path))
        self.piece_model = YOLO(str(self.piece_model_path))
        self.aux_piece_model = (
            YOLO(str(self.aux_piece_model_path))
            if (self.aux_piece_model_path and self.aux_piece_model_path.exists())
            else None
        )
        self.fallback_board_model = (
            YOLO(str(self.fallback_board_model_path))
            if (
                self.fallback_board_model_path
                and self.fallback_board_model_path.exists()
                and self.fallback_board_model_path.resolve() != self.board_model_path.resolve()
            )
            else None
        )

        if getattr(self.board_model, "task", "") not in ("pose", "segment"):
            raise ValueError("Model 1 bắt buộc phải là YOLO-Pose (4 góc) hoặc YOLO-Seg (bàn cờ).")

    def _predict_board_quad(
        self,
        model: YOLO,
        preprocessed: np.ndarray,
        board_conf: float,
    ) -> tuple[np.ndarray, list[float], float, np.ndarray | None, str] | None:
        """Dự đoán 4 góc bàn cờ từ model YOLO-Pose (trực tiếp 4 keypoint) hoặc YOLO-Seg (mask + 4-line fit).
        Trả về (quad_4x2, [bx1, by1, bx2, by2], conf, raw_poly, task_kind) hoặc None.
        """
        h, w = preprocessed.shape[:2]
        task = getattr(model, "task", "")
        b_pred = model.predict(preprocessed, conf=board_conf, verbose=False)[0]

        def _has_valid(pred: Any) -> bool:
            if pred.boxes is None or len(pred.boxes) == 0:
                return False
            if task == "pose":
                return pred.keypoints is not None and len(pred.keypoints.xy) > 0
            return pred.masks is not None and len(pred.masks.xy) > 0

        if not _has_valid(b_pred) and board_conf > 0.20:
            b_pred = model.predict(preprocessed, conf=max(0.18, board_conf * 0.55), verbose=False)[0]
        if not _has_valid(b_pred):
            return None

        b_confs = b_pred.boxes.conf.cpu().numpy()
        best_idx = int(np.argmax(b_confs))
        best_conf = float(b_confs[best_idx])
        box_xyxy = [float(v) for v in b_pred.boxes.xyxy[best_idx].cpu().numpy()]

        if task == "pose":
            kpts = b_pred.keypoints.xy[best_idx].cpu().numpy().astype(np.float32)
            if kpts.shape[0] < 4:
                return None
            quad = order_corners(kpts[:4])
            if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
                return None
            return quad, box_xyxy, best_conf, quad.copy(), "pose"

        raw_poly = b_pred.masks.xy[best_idx]
        refined_poly = _refine_mask_morphology(raw_poly, (h, w))
        coarse_quad = _hull_to_quad(refined_poly)
        if coarse_quad is None or not cv2.isContourConvex(coarse_quad.reshape(-1, 1, 2)):
            return None
        pre_gray = cv2.cvtColor(preprocessed, cv2.COLOR_BGR2GRAY)
        quad = fit_quad_from_mask_lines(refined_poly, coarse_quad, pre_gray, _checkerboard_grid_score)
        return quad, box_xyxy, best_conf, raw_poly, "segment"

    def _run_piece_detector(
        self,
        model: YOLO,
        piece_roi: np.ndarray,
        conf: float,
        crop_x1: int,
        crop_y1: int,
        anchor_ratio: float,
        low_conf_warn: float,
        H: np.ndarray,
        H_total: np.ndarray,
        use_flip_tta: bool = False,
    ) -> list[tuple[DetectedPiece, int | None, int | None]]:
        """Chạy suy luận 1 model quân cờ trên vùng ROI bàn cờ (tự nâng imgsz=800 với ảnh lớn,
        hỗ trợ Horizontal-Flip TTA để tăng độ bao phủ trên góc nghiêng khó) + chiếu tọa độ chân đế.
        """
        roi_h, roi_w = piece_roi.shape[:2]
        infer_imgsz = 800 if max(roi_h, roi_w) >= 720 else 640
        p_pred = model.predict(
            piece_roi, conf=conf, imgsz=infer_imgsz, iou=0.48, agnostic_nms=True, verbose=False
        )[0]

        boxes_list: list[np.ndarray] = []
        confs_list: list[np.ndarray] = []
        cls_list: list[np.ndarray] = []

        if p_pred.boxes is not None and len(p_pred.boxes) > 0:
            boxes_list.append(p_pred.boxes.xyxy.cpu().numpy())
            confs_list.append(p_pred.boxes.conf.cpu().numpy())
            cls_list.append(p_pred.boxes.cls.cpu().numpy().astype(int))

        if use_flip_tta:
            roi_flip = cv2.flip(piece_roi, 1)
            f_pred = model.predict(
                roi_flip, conf=max(conf, 0.36), imgsz=infer_imgsz, iou=0.48, agnostic_nms=True, verbose=False
            )[0]
            if f_pred.boxes is not None and len(f_pred.boxes) > 0:
                fb = f_pred.boxes.xyxy.cpu().numpy().copy()
                fb_unflip = fb.copy()
                fb_unflip[:, 0] = roi_w - fb[:, 2]
                fb_unflip[:, 2] = roi_w - fb[:, 0]
                boxes_list.append(fb_unflip)
                # Ưu tiên nhẹ ảnh thuận gốc (0.96) khi trùng box
                confs_list.append(f_pred.boxes.conf.cpu().numpy() * 0.96)
                cls_list.append(f_pred.boxes.cls.cpu().numpy().astype(int))

        items: list[tuple[DetectedPiece, int | None, int | None]] = []
        if not boxes_list:
            return items

        boxes_xyxy = np.concatenate(boxes_list, axis=0)
        confs = np.concatenate(confs_list, axis=0)
        cls_ids = np.concatenate(cls_list, axis=0)
        names_map = model.names

        keep_indices = _class_agnostic_nms_boxes(boxes_xyxy, confs, cls_ids, iou_thresh=0.46)
        for idx_k in keep_indices:
            box, c_val, cid = boxes_xyxy[idx_k], confs[idx_k], cls_ids[idx_k]
            cname = str(names_map[cid])
            fen_char = CLASS_TO_FEN.get(cname)
            if fen_char is None:
                continue
            x1 = float(box[0]) + crop_x1
            y1 = float(box[1]) + crop_y1
            x2 = float(box[2]) + crop_x1
            y2 = float(box[3]) + crop_y1
            px = 0.5 * (x1 + x2)
            py = y1 + anchor_ratio * (y2 - y1)

            wx, wy = project_point_homogeneous(H.astype(np.float64), px, py)
            col_f, row_f = project_point_homogeneous(H_total, px, py)
            in_bounds = (-0.28 <= col_f <= 8.28) and (-0.28 <= row_f <= 8.28)

            raw_c: int | None = None
            raw_r: int | None = None
            if in_bounds:
                raw_c = int(np.clip(int(np.floor(col_f)), 0, 7))
                raw_r = int(np.clip(int(np.floor(row_f)), 0, 7))

            det = DetectedPiece(
                class_name=cname,
                fen_char=fen_char,
                vi_name=FEN_TO_VI[fen_char],
                confidence=float(c_val),
                bbox=[x1, y1, x2, y2],
                foot_orig=[px, py],
                foot_warped=[wx, wy],
                square=None,
                row=None,
                col=None,
                on_board=in_bounds,
                low_confidence=float(c_val) < low_conf_warn,
            )
            items.append((det, raw_r, raw_c))
        return items

    def analyze(
        self,
        image_bgr: np.ndarray,
        board_conf: float = 0.35,
        piece_conf: float = 0.35,
        low_conf_warn: float = 0.60,
        warp_size: int = 800,
        board_method: str = "hybrid",  # "hybrid" | "model_only" | "xla_only"
        auto_grid_hough: bool = True,
        border_inset_pct: float = 4.5,
        foot_anchor_ratio: float = 0.78,
        auto_foot_anchor: bool = True,
        orientation: str = "auto",
        team_color_mode: str = "auto",
        preprocess_cfg: PreprocessConfig | None = None,
        manual_corners: list[list[float]] | None = None,
    ) -> VisionResult:
        t0 = time.perf_counter()
        res = VisionResult(success=False)

        if image_bgr is None or image_bgr.size == 0:
            res.report.add_error(
                "E_IMG_INVALID",
                "Ảnh đầu vào không hợp lệ",
                "Không thể giải mã hoặc đọc dữ liệu ảnh.",
                suggestion="Kiểm tra lại định dạng file (.jpg, .png, .webp) và tải lên lại.",
            )
            return res

        # 1. Tiền xử lý XLA chọn lọc (Bilateral + CLAHE kênh L) làm ảnh chuẩn đầu vào thống nhất cho cả 2 model
        preprocessed = preprocess_image(image_bgr, preprocess_cfg)
        res.preprocessed_bgr = preprocessed

        # 2. Xác định 4 góc bàn cờ: HỖ TRỢ CẢ TỰ ĐỘNG (YOLO-Seg) LẪN CHỈNH TAY (Manual Corners)
        h, w = image_bgr.shape[:2]
        res.image_size = [w, h]
        raw_poly: np.ndarray | None = None
        quad: np.ndarray | None = None

        if manual_corners is not None:
            try:
                pts = np.asarray(manual_corners, dtype=np.float32).reshape(4, 2)
                pts[:, 0] = np.clip(pts[:, 0], 0, max(1, w - 1))
                pts[:, 1] = np.clip(pts[:, 1], 0, max(1, h - 1))
                quad = order_corners(pts)
                if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
                    raise ValueError("Tứ giác 4 góc chỉnh tay bị lõm hoặc cắt chéo.")
                res.corner_mode = "manual"
                res.board_method_used = "manual"
                res.board_confidence = 1.0
                raw_poly = quad.copy()
                res.report.add_info(
                    "I_MANUAL_CORNERS",
                    "Đang sử dụng 4 góc bàn cờ chỉnh tay",
                    "Hệ thống đã tính lại ma trận phối cảnh Homography H trực tiếp từ 4 góc bạn vừa kéo chỉnh.",
                )
            except Exception as exc:
                res.report.add_error(
                    "E_MANUAL_CORNERS_INVALID",
                    "4 góc chỉnh tay không hợp lệ",
                    f"Không thể dựng tứ giác lồi từ 4 điểm đã chọn ({exc}).",
                    suggestion="Đảm bảo 4 góc tạo thành tứ giác không cắt chéo hoặc bấm Khôi phục Tự động.",
                )
                res.annotated_bgr = image_bgr.copy()
                res.processing_ms = (time.perf_counter() - t0) * 1000.0
                return res
            bx1, by1 = float(quad[:, 0].min()), float(quad[:, 1].min())
            bx2, by2 = float(quad[:, 0].max()), float(quad[:, 1].max())
        elif board_method == "xla_only":
            res.corner_mode = "auto"
            res.board_method_used = "xla_only"
            xla_det = detect_board_pure_xla(preprocessed, warp_size=warp_size)
            if xla_det is None:
                res.report.add_error(
                    "E_BOARD_NOT_FOUND",
                    "Xử lý ảnh thuần (XLA) không tìm thấy bàn cờ",
                    "Thuật toán thuần XLA (Canny + Contour + Hough + Caro 64 ô) không tách được tứ giác bàn cờ rõ ràng trên ảnh này.",
                    suggestion="Thử chuyển sang chế độ 'Kết hợp Model AI + XLA' hoặc dùng nút 'Chỉnh nắn 4 góc bằng tay'.",
                )
                res.annotated_bgr = image_bgr.copy()
                res.processing_ms = (time.perf_counter() - t0) * 1000.0
                return res
            quad, xla_conf = xla_det
            raw_poly = quad.copy()
            res.board_confidence = xla_conf
            bx1, by1 = float(quad[:, 0].min()), float(quad[:, 1].min())
            bx2, by2 = float(quad[:, 0].max()), float(quad[:, 1].max())
            res.report.add_info(
                "I_BOARD_PURE_XLA",
                "Đang nhận diện bàn cờ bằng Xử lý ảnh thuần (XLA)",
                "Đã tìm 4 góc bàn cờ không dùng Model AI (Canny + Hình thái học + Contour/Hough + Kiểm định caro 64 ô).",
            )
        else:
            res.corner_mode = "auto"
            res.board_method_used = "model_only" if board_method == "model_only" else "hybrid"
            det_primary = self._predict_board_quad(self.board_model, preprocessed, board_conf)
            used_board_task = getattr(self.board_model, "task", "segment")

            if det_primary is None and board_method == "hybrid" and self.fallback_board_model is not None:
                det_primary = self._predict_board_quad(self.fallback_board_model, preprocessed, board_conf)
                if det_primary is not None:
                    used_board_task = det_primary[4]

            if det_primary is None:
                if board_method == "hybrid":
                    xla_fb = detect_board_pure_xla(preprocessed, warp_size=warp_size)
                    if xla_fb is not None:
                        quad, xla_conf = xla_fb
                        raw_poly = quad.copy()
                        res.board_confidence = xla_conf
                        res.board_method_used = "hybrid_xla_fallback"
                        used_board_task = "xla"
                        bx1, by1 = float(quad[:, 0].min()), float(quad[:, 1].min())
                        bx2, by2 = float(quad[:, 0].max()), float(quad[:, 1].max())
                        res.report.add_info(
                            "I_HYBRID_XLA_FALLBACK",
                            "Đã tự động cứu nhận diện bàn cờ bằng XLA",
                            "Model AI chưa bắt được bàn cờ ở ảnh này nên chế độ Kết hợp đã tự chuyển sang thuật toán XLA tìm 4 góc.",
                        )
                    else:
                        quad = None
                else:
                    quad = None

                if quad is None:
                    res.report.add_error(
                        "E_BOARD_NOT_FOUND",
                        "Không phát hiện được bàn cờ",
                        f"Model bàn cờ không tìm thấy bàn cờ nào với ngưỡng tin cậy {board_conf:.2f}.",
                        suggestion="Đảm bảo cả 4 góc bàn cờ nằm trọn trong khung hình, thử giảm ngưỡng tin cậy hoặc dùng chế độ Chỉnh tay 4 góc.",
                    )
                    res.annotated_bgr = image_bgr.copy()
                    res.processing_ms = (time.perf_counter() - t0) * 1000.0
                    return res
            else:
                quad, box_xyxy, best_b_conf, raw_poly, used_board_task = det_primary
                res.board_confidence = best_b_conf
                bx1, by1, bx2, by2 = box_xyxy

                if best_b_conf < 0.65:
                    res.report.add_warning(
                        "W_BOARD_LOW_CONF",
                        "Độ tin cậy bàn cờ thấp",
                        f"Model chỉ đạt {best_b_conf * 100:.1f}% khi nhận diện bàn cờ.",
                        suggestion="Kiểm tra xem có vật cản lớn che bàn cờ hoặc dùng nút Chỉnh tay 4 góc để căn lại.",
                    )

        res.corners = quad.tolist()

        # 3. Chương 8 (CT 8.1 & CT 8.3): Biến đổi phối cảnh Homography H + Nội suy bậc ba INTER_CUBIC
        dst = np.array(
            [[0, 0], [warp_size - 1, 0], [warp_size - 1, warp_size - 1], [0, warp_size - 1]],
            dtype=np.float32,
        )
        H = cv2.getPerspectiveTransform(quad, dst).astype(np.float64)
        warped = cv2.warpPerspective(preprocessed, H, (warp_size, warp_size), flags=cv2.INTER_CUBIC)

        # 3.5 Khóa khung lưới 8x8:
        manual_mx = int(round(warp_size * (border_inset_pct / 100.0)))
        manual_bounds = (manual_mx, manual_mx, warp_size - 1 - manual_mx, warp_size - 1 - manual_mx)

        if res.corner_mode == "manual":
            grid_bounds = (0, 0, warp_size - 1, warp_size - 1)
            res.grid_method = "manual_corners_exact"
            res.hough_lines_count = {"vertical": 0, "horizontal": 0}
            res.edges_hough_bgr = None
        elif res.board_method_used == "model_only":
            if used_board_task == "pose":
                # YOLO-Pose 4 góc dự đoán TRỰC TIẾP đúng 4 góc lưới 8x8 -> khóa nguyên [0..799] không cắt lề!
                grid_bounds = (0, 0, warp_size - 1, warp_size - 1)
                res.grid_method = "pose4_model_only"
            else:
                grid_bounds = manual_bounds
                res.grid_method = "model_only_direct"
            res.hough_lines_count = {"vertical": 0, "horizontal": 0}
            res.edges_hough_bgr = None
        else:
            if auto_grid_hough and res.board_method_used == "hybrid" and used_board_task == "pose":
                # Chế độ Hybrid với YOLO-Pose 4 góc: vi chỉnh siêu tốc ±0.28 ô (không thể nhảy lệch hàng/cột!)
                H, warped, grid_bounds, align_tag, line_counts, pose_align_sc = polish_corners_micro_8dof(
                    preprocessed, quad, warp_size=warp_size, pad_frac=0.08, max_drift_sq=0.28
                )
                res.grid_method = align_tag
                res.hough_lines_count = line_counts
                res.edges_hough_bgr = None

                # Nếu Pose gặp ảnh quá dị (bàn gập rãnh đậm, quá tối, hoặc chụp xa) -> tự đối chiếu chéo với YOLO-Seg dự phòng!
                pose_parity = _checkerboard_parity_contrast(warped, grid_bounds)
                if (
                    self.fallback_board_model is not None
                    and (res.board_confidence < 0.78 or pose_align_sc < 15.0 or pose_parity < 16.0)
                ):
                    fb_det = self._predict_board_quad(self.fallback_board_model, preprocessed, max(0.20, board_conf * 0.75))
                    if fb_det is not None:
                        fb_quad, fb_box, fb_conf, _, _ = fb_det
                        H_fb, w_fb, gb_fb, tag_fb, lc_fb = align_board_padded_8dof(
                            preprocessed, fb_quad, warp_size=warp_size, pad_frac=0.14
                        )
                        fb_gray = cv2.cvtColor(w_fb, cv2.COLOR_BGR2GRAY).astype(np.float32)
                        fb_sc = strict_checkerboard_alignment_score(fb_gray, *gb_fb, check_outer_leak=False)
                        fb_parity = _checkerboard_parity_contrast(w_fb, gb_fb)
                        if fb_parity >= 14.0 and (pose_parity < 12.0 or fb_sc >= pose_align_sc + 22.0):
                            H, warped, grid_bounds = H_fb, w_fb, gb_fb
                            res.grid_method = f"seg_crosscheck+{tag_fb}"
                            res.hough_lines_count = lc_fb
                            res.board_confidence = max(res.board_confidence, fb_conf)
                            bx1, by1, bx2, by2 = fb_box
            elif auto_grid_hough:
                H, warped, grid_bounds, align_tag, line_counts = align_board_padded_8dof(
                    preprocessed, quad, warp_size=warp_size, pad_frac=0.14
                )
                res.grid_method = align_tag
                res.hough_lines_count = line_counts
                res.edges_hough_bgr = None
            else:
                grid_bounds = manual_bounds
                res.grid_method = "manual_inset"
                res.hough_lines_count = {"vertical": 0, "horizontal": 0}
                res.edges_hough_bgr = None

            # Tầng 3: Luôn chiếu ngược đúng 4 góc lưới 8×8 chuẩn về ảnh gốc qua H^{-1}
            exact_quad = backproject_grid_corners(H, grid_bounds)
            if exact_quad is not None:
                quad = exact_quad
                res.corners = quad.tolist()
                bx1 = min(bx1, float(quad[:, 0].min()))
                by1 = min(by1, float(quad[:, 1].min()))
                bx2 = max(bx2, float(quad[:, 0].max()))
                by2 = max(by2, float(quad[:, 1].max()))

        res.grid_bounds = list(grid_bounds)

        # Chương 8 (Mục 8.3.3 — Ghép các phép biến hình bằng nhân ma trận 3x3):
        # H_grid chuyển từ ảnh phẳng 800x800 sang hệ tọa độ lưới chuẩn [0..8] x [0..8]
        # => H_total = H_grid @ H_board chiếu trực tiếp từ ảnh gốc nghiêng sang tọa độ ô cờ (col_f, row_f)
        gx0, gy0, gx1, gy1 = grid_bounds
        inner_w = max(8.0, float(gx1 - gx0))
        inner_h = max(8.0, float(gy1 - gy0))
        H_grid = np.array(
            [
                [8.0 / inner_w, 0.0, -8.0 * gx0 / inner_w],
                [0.0, 8.0 / inner_h, -8.0 * gy0 / inner_h],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        H_total = H_grid @ H.astype(np.float64)
        res.homography_total = H_total.tolist()

        # Kiểm tra cấu trúc xen kẽ ô sáng/tối 8x8 để chặn trường hợp ảnh nhiễu/không có bàn cờ (chỉ chặn cứng ở chế độ tự động)
        parity_contrast = _checkerboard_parity_contrast(warped, grid_bounds)
        if parity_contrast < 10.0:
            if res.corner_mode == "auto":
                res.report.add_error(
                    "E_BOARD_NOT_FOUND",
                    "Không phát hiện cấu trúc bàn cờ 8×8 hợp lệ",
                    f"Vùng dự đoán không có độ tương phản ô caro sáng/tối đặc trưng của bàn cờ (score={parity_contrast:.1f}).",
                    suggestion="Kiểm tra xem ảnh đầu vào có chứa bàn cờ vua rõ nét hay không.",
                )
                res.annotated_bgr = image_bgr.copy()
                res.processing_ms = (time.perf_counter() - t0) * 1000.0
                return res
            res.report.add_warning(
                "W_LOW_CHECKERBOARD_CONTRAST",
                "Độ tương phản ô bàn cờ thấp ở vùng chỉnh tay",
                f"Độ tương phản giữa ô sáng/tối đạt {parity_contrast:.1f} — hãy kiểm tra xem 4 góc đã ôm đúng lưới 8×8 chưa.",
            )

        res.warped_bgr = warped

        # Đánh giá ánh sáng TRÊN CHÍNH MẶT BÀN CỜ (không bị nền trắng xung quanh làm báo lóa giả!)
        lighting = analyze_lighting_quality(warped)
        res.lighting = lighting
        if lighting.condition == "dark":
            res.report.add_warning(
                "W_LIGHTING_DARK",
                "Bàn cờ hơi tối / thiếu sáng",
                f"Độ sáng trung bình trên bàn cờ thấp (L={lighting.mean_luminance:.1f}). Hệ thống đã bật CLAHE để bù sáng.",
                suggestion="Nên tăng ánh sáng đều trên bàn cờ để đạt độ chính xác cao nhất.",
            )
        elif lighting.condition == "bright":
            res.report.add_warning(
                "W_LIGHTING_BRIGHT",
                "Bàn cờ bị sáng gắt / lóa",
                f"Độ sáng trên bàn cờ cao (L={lighting.mean_luminance:.1f}, tỉ lệ cháy sáng {lighting.overexposed_ratio*100:.1f}%).",
                suggestion="Tránh chiếu đèn trực tiếp gây lóa lên bề mặt bàn cờ và quân trắng.",
            )
        elif lighting.condition == "low_contrast":
            res.report.add_warning(
                "W_LIGHTING_LOW_CONTRAST",
                "Độ tương phản bàn cờ thấp",
                f"Độ lệch chuẩn ánh sáng trên bàn cờ thấp (std={lighting.contrast_std:.1f}).",
                suggestion="Đã áp dụng CLAHE để tăng tách biệt giữa các ô cờ và quân cờ.",
            )

        # 4. Model 2: Nhận diện quân cờ trên CHÍNH ảnh đã tiền xử lý XLA sạch (crop vùng bàn cờ + đệm 12-15%)
        # Tự động ước lượng tỉ lệ chân đế y-anchor theo độ nghiêng phối cảnh tứ giác (Ch. 8) khi auto_foot_anchor=True
        eff_anchor = _estimate_adaptive_foot_anchor(quad) if auto_foot_anchor else foot_anchor_ratio
        res.foot_anchor_used = eff_anchor

        bw_box, bh_box = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
        crop_x1 = max(0, int(round(bx1 - 0.12 * bw_box)))
        crop_y1 = max(0, int(round(by1 - 0.15 * bh_box)))
        crop_x2 = min(w, int(round(bx2 + 0.12 * bw_box)))
        crop_y2 = min(h, int(round(by2 + 0.12 * bh_box)))

        piece_roi = preprocessed[crop_y1:crop_y2, crop_x1:crop_x2]
        prelim_items = self._run_piece_detector(
            self.piece_model,
            piece_roi,
            piece_conf,
            crop_x1,
            crop_y1,
            eff_anchor,
            low_conf_warn,
            H,
            H_total,
            use_flip_tta=True,
        )
        res.off_board_count = sum(1 for det, _, _ in prelim_items if not det.on_board)
        raw_rc_for_orient: list[tuple[int, int, str]] = [
            (rr, rc, det.fen_char)
            for det, rr, rc in prelim_items
            if det.on_board and rr is not None and rc is not None
        ]

        # 4.5 Phân tách màu 2 phe tự động (K-Means LAB) trên ảnh đã tiền xử lý XLA
        on_board_prelim = [det for det, _, _ in prelim_items if det.on_board]
        if _reclassify_teams_kmeans_lab(preprocessed, on_board_prelim, team_color_mode, res.report):
            raw_rc_for_orient = [
                (rr, rc, det.fen_char)
                for det, rr, rc in prelim_items
                if det.on_board and rr is not None and rc is not None
            ]

        # 5. Chốt hướng bàn cờ (kết hợp kiểm tra chẵn/lẻ màu ô FIDE) & điền ma trận 8x8
        even_minus_odd = _measure_even_minus_odd_brightness(warped, grid_bounds)
        chosen_orientation = (
            _infer_orientation(raw_rc_for_orient, even_minus_odd=even_minus_odd)
            if orientation == "auto"
            else orientation
        )
        res.orientation_used = chosen_orientation

        best_per_square: dict[str, DetectedPiece] = {}
        for det, raw_r, raw_c in prelim_items:
            if det.on_board and raw_r is not None and raw_c is not None:
                cr, cc = _grid_to_chess_rc(raw_r, raw_c, chosen_orientation)
                sq = _chess_rc_to_square(cr, cc)
                det.row = cr
                det.col = cc
                det.square = sq

                if sq in best_per_square:
                    prev = best_per_square[sq]
                    if det.confidence > prev.confidence:
                        best_per_square[sq] = det
                    # Đã tự động giữ quân có độ tin cậy cao hơn, không cần spam cảnh báo nhẹ
                else:
                    best_per_square[sq] = det
            res.detections.append(det)

        # 5.2 Tầng 2 Ensemble thông minh (nếu có model phụ trợ, vd: s3k_topdown bổ sung cho s4k):
        # Chỉ vớt các ô đang trống mà:
        # (a) model phụ đạt độ tự tin cao (>= 0.45), VÀ
        # (b) hậu kiểm màu trung vị LAB (Ch. 5) xác nhận ô đó có khối vật thể 3D thực sự (chặn logo in phẳng như logo Mã US Chess tại h1!)
        if self.aux_piece_model is not None and len(best_per_square) < 32:
            aux_conf_thresh = max(piece_conf, 0.45)
            aux_items = self._run_piece_detector(
                self.aux_piece_model,
                piece_roi,
                aux_conf_thresh,
                crop_x1,
                crop_y1,
                eff_anchor,
                low_conf_warn,
                H,
                H_total,
            )
            aux_on_board = [det for det, _, _ in aux_items if det.on_board]
            if aux_on_board:
                _reclassify_teams_kmeans_lab(preprocessed, aux_on_board, team_color_mode, ErrorReport())

            # Tính màu nền LAB trung vị của các ô trống theo 2 nhóm chẵn/lẻ để lọc logo in phẳng
            warped_lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
            gx0_e, gy0_e, gx1_e, gy1_e = grid_bounds
            sw_e = max(8.0, (gx1_e - gx0_e) / 8.0)
            sh_e = max(8.0, (gy1_e - gy0_e) / 8.0)
            sq_lab_med: dict[str, tuple[int, np.ndarray]] = {}
            bg_samples: dict[int, list[np.ndarray]] = {0: [], 1: []}
            for rr in range(8):
                for rc in range(8):
                    cr_e, cc_e = _grid_to_chess_rc(rr, rc, chosen_orientation)
                    sq_e = _chess_rc_to_square(cr_e, cc_e)
                    px0 = int(round(gx0_e + (rc + 0.25) * sw_e))
                    px1 = max(px0 + 2, int(round(gx0_e + (rc + 0.75) * sw_e)))
                    py0 = int(round(gy0_e + (rr + 0.25) * sh_e))
                    py1 = max(py0 + 2, int(round(gy0_e + (rr + 0.75) * sh_e)))
                    med = np.median(warped_lab[py0:py1, px0:px1].reshape(-1, 3), axis=0)
                    par = (rr + rc) % 2
                    sq_lab_med[sq_e] = (par, med)
                    if sq_e not in best_per_square:
                        bg_samples[par].append(med)
            bg_ref = {
                par: np.median(np.asarray(vals, dtype=np.float32), axis=0)
                for par, vals in bg_samples.items()
                if len(vals) >= 3
            }

            aux_best: dict[str, DetectedPiece] = {}
            for det, raw_r, raw_c in aux_items:
                if not det.on_board or raw_r is None or raw_c is None:
                    continue
                cr, cc = _grid_to_chess_rc(raw_r, raw_c, chosen_orientation)
                sq = _chess_rc_to_square(cr, cc)
                if sq in best_per_square:
                    continue
                # Chặn hình in/logo phẳng trên mặt bàn cờ (có màu trung vị gần nền ô trống, < 32.0)
                if sq in sq_lab_med:
                    par, med = sq_lab_med[sq]
                    if par in bg_ref and float(np.linalg.norm(med - bg_ref[par])) < 32.0:
                        continue
                det.row = cr
                det.col = cc
                det.square = sq
                if sq not in aux_best or det.confidence > aux_best[sq].confidence:
                    aux_best[sq] = det

            recovered: list[str] = []
            for sq, det in sorted(aux_best.items(), key=lambda kv: kv[1].confidence, reverse=True):
                if len(best_per_square) >= 32:
                    break
                best_per_square[sq] = det
                res.detections.append(det)
                recovered.append(sq)

            if recovered:
                res.ensemble_recovered_squares = sorted(recovered)

        # 5.3 Hậu kiểm chuẩn FIDE — Giải nhập nhằng Vua ↔ Hậu:
        # Theo luật FIDE, mỗi bên chỉ có duy nhất 1 Vua. Nếu YOLO nhận ra 2 Vua cùng màu nhưng 0 Hậu,
        # quân Vua có độ tin cậy thấp hơn gần như chắc chắn là Hậu (hình dáng cao gần giống Vua nhất).
        for king_sym, queen_sym, side_vi in (("K", "Q", "Trắng"), ("k", "q", "Đen")):
            kings = [det for det in best_per_square.values() if det.fen_char == king_sym]
            queens = [det for det in best_per_square.values() if det.fen_char == queen_sym]
            if len(kings) == 2 and len(queens) == 0:
                kings.sort(key=lambda d: d.confidence, reverse=True)
                demoted = kings[1]
                demoted.fen_char = queen_sym
                demoted.vi_name = FEN_TO_VI[queen_sym]
                demoted.class_name = f"{'white' if queen_sym.isupper() else 'black'}-queen"

        for sq, det in best_per_square.items():
            assert det.row is not None and det.col is not None
            res.board_matrix[det.row][det.col] = det.fen_char
            res.confidence_matrix[det.row][det.col] = det.confidence
            res.piece_map[sq] = det.fen_char
            res.square_confidences[sq] = det.confidence

        # Chỉ cảnh báo các lỗi nhận diện quân cờ thật sự nghiêm trọng (0 quân, >1 Vua, >16 quân/phe, Tốt hàng 1/8).
        # Không spam cảnh báo độ tin cậy thấp, nghi ngờ bỏ sót hay thông tin lọc quân ngoài bàn.
        res.low_conf_squares = []
        res.suspected_missing_squares = []

        res.board_fen_placement = matrix_to_fen_placement(res.board_matrix)
        _validate_piece_sanity(res.piece_map, res.report)

        # Kiểm tra thế cờ & FEN chuẩn FIDE (học từ ScanChess & Chessions)
        from .chess_rules import validate_board_position
        pos_val = validate_board_position(res.piece_map, turn="w")
        res.position_validation = pos_val.to_dict()
        res.invalid_squares = pos_val.invalid_squares

        # 6. Vẽ ảnh minh họa trực quan
        annotated = image_bgr.copy()
        mask_poly = raw_poly.astype(np.int32)
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [mask_poly], (0, 210, 120))
        annotated = cv2.addWeighted(overlay, 0.18, annotated, 0.82, 0)
        cv2.polylines(annotated, [quad.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 3)

        for lbl, col, (cx, cy) in zip(
            ["TL", "TR", "BR", "BL"],
            [(0, 80, 255), (0, 200, 255), (255, 0, 200), (255, 220, 0)],
            quad,
        ):
            pt = (int(round(cx)), int(round(cy)))
            cv2.circle(annotated, pt, 7, col, -1)
            cv2.circle(annotated, pt, 8, (255, 255, 255), 2)
            cv2.putText(annotated, lbl, (pt[0] + 8, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(annotated, lbl, (pt[0] + 8, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

        for d in res.detections:
            x1, y1, x2, y2 = [int(round(v)) for v in d.bbox]
            if not d.on_board:
                box_col = (140, 140, 140)
            elif d.fen_char.isupper():
                box_col = (255, 190, 60)
            else:
                box_col = (80, 255, 120)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_col, 2)
            fx, fy = int(round(d.foot_orig[0])), int(round(d.foot_orig[1]))
            cv2.circle(annotated, (fx, fy), 4, (0, 0, 255), -1)
            tag = f"{d.fen_char}@{d.square or 'OUT'} {int(round(d.confidence*100))}%"
            cv2.putText(annotated, tag, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(annotated, tag, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, box_col, 1, cv2.LINE_AA)

        res.annotated_bgr = annotated
        res.warped_grid_bgr = _draw_warped_with_pieces(warped, list(best_per_square.values()), grid_bounds, chosen_orientation)
        res.success = True
        res.processing_ms = (time.perf_counter() - t0) * 1000.0
        return res
