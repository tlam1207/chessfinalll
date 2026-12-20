"""Module nhận diện và tinh chỉnh 4 góc bàn cờ chính xác cao (Padded-Warp + Alternating-Gradient
Lattice + Within-Square IQR + Safe 8-DOF Corner Polish).

Giải quyết triệt để 4 lỗi kinh điển của các hệ thống nhận diện bàn cờ:
1. Lệch nửa ô / bị kéo vào bóng cạnh quân cờ (nhờ tín hiệu biên đổi dấu `alt_x / alt_y` và phạt
   độ phân tán IQR trong lòng 64 ô cờ — bất biến với quân cờ đứng trên hàng 1-2-7-8).
2. Bị YOLO-Seg cắt hụt 1 hàng/cột mép (hoặc ôm thêm viền gỗ/bàn phím ngoài) nhờ nắn phẳng có
   lề mở rộng 15% xung quanh vùng dự đoán rồi dò đúng lưới 8×8 thật trên toàn khung mở rộng.
3. Nhầm lưới 7×8 hoặc trượt ra viền gỗ nhờ kiểm tra đồng thời 4 hàng/cột biên ngoài + phạt rò rỉ
   caro bên ngoài khung (outer leak penalty).
4. Lệch phối cảnh riêng từng góc nhờ vi chỉnh 8 bậc tự do (8-DOF) an toàn, đơn điệu.
"""

from __future__ import annotations

import math
from typing import Callable

import cv2
import numpy as np


_CHESS_RING_UNIT = np.array(
    [
        [math.cos(2.0 * math.pi * k / 16.0), math.sin(2.0 * math.pi * k / 16.0)]
        for k in range(16)
    ],
    dtype=np.float32,
)


def order_corners_cw(pts: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm góc theo chiều kim đồng hồ bắt đầu từ Top-Left: [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cw = pts[np.argsort(angles)]
    tl_idx = int(np.argmin(cw[:, 0] + cw[:, 1]))
    return np.roll(cw, -tl_idx, axis=0).astype(np.float32)


def _intersect_lines(line1: tuple[float, float, float], line2: tuple[float, float, float]) -> np.ndarray | None:
    a1, b1, c1 = line1
    a2, b2, c2 = line2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return np.array([x, y], dtype=np.float32)


def _fit_line_ransac_huber(pts: np.ndarray, inlier_thresh: float) -> tuple[float, float, float] | None:
    """Fit đường thẳng a*x + b*y + c = 0 bền nhiễu (chống đầu quân cờ thò ra khỏi cạnh mask)."""
    n = len(pts)
    if n < 6:
        return None
    pts_f = pts.astype(np.float32)
    best_inliers: np.ndarray | None = None
    best_count = -1
    step = max(1, n // 12)
    idxs = list(range(0, n, step))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    for ii in range(len(idxs)):
        i = idxs[ii]
        for jj in range(ii + 1, len(idxs)):
            j = idxs[jj]
            p1, p2 = pts_f[i], pts_f[j]
            dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
            norm = math.hypot(dx, dy)
            if norm < 10.0:
                continue
            a, b = -dy / norm, dx / norm
            c = -(a * float(p1[0]) + b * float(p1[1]))
            dists = np.abs(a * pts_f[:, 0] + b * pts_f[:, 1] + c)
            mask = dists <= inlier_thresh
            cnt = int(mask.sum())
            if cnt > best_count:
                best_count = cnt
                best_inliers = mask

    use_pts = pts_f[best_inliers] if (best_inliers is not None and best_count >= 5) else pts_f
    vx, vy, x0, y0 = cv2.fitLine(use_pts.reshape(-1, 1, 2), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    norm = math.hypot(float(vx), float(vy))
    if norm < 1e-6:
        return None
    a = -float(vy) / norm
    b = float(vx) / norm
    c = -(a * float(x0) + b * float(y0))
    return (a, b, c)


def _resample_closed_polygon(poly: np.ndarray, num_samples: int = 360) -> np.ndarray:
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 4:
        return pts
    closed = np.vstack([pts, pts[0:1]])
    seg_lens = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-3:
        return pts
    targets = np.linspace(0.0, total, num_samples, endpoint=False)
    xs = np.interp(targets, cum, closed[:, 0])
    ys = np.interp(targets, cum, closed[:, 1])
    return np.column_stack([xs, ys]).astype(np.float32)


def fit_quad_from_mask_lines(
    refined_poly: np.ndarray,
    coarse_quad: np.ndarray,
    gray_img: np.ndarray,
    grid_score_fn: Callable[[np.ndarray, int, int, int, int], float],
) -> np.ndarray:
    """Tầng 1: Fit 4 đường thẳng cạnh bàn cờ bằng RANSAC + Huber rồi lấy 4 giao điểm sắc nét."""
    if refined_poly is None or len(refined_poly) < 8 or coarse_quad is None:
        return coarse_quad

    h, w = gray_img.shape[:2]
    q0 = order_corners_cw(coarse_quad)
    samples = _resample_closed_polygon(refined_poly, num_samples=360)

    edge_buckets: list[list[np.ndarray]] = [[], [], [], []]
    edges_vec = [q0[(i + 1) % 4] - q0[i] for i in range(4)]
    edges_len = [max(1.0, float(np.linalg.norm(v))) for v in edges_vec]

    for pt in samples:
        best_e = -1
        best_d = 1e9
        for e in range(4):
            a = q0[e]
            v = edges_vec[e]
            L = edges_len[e]
            t = float(np.dot(pt - a, v) / (L * L))
            if t < 0.12 or t > 0.88:
                continue
            proj = a + t * v
            d = float(np.linalg.norm(pt - proj))
            if d < best_d:
                best_d = d
                best_e = e
        if best_e >= 0 and best_d <= max(14.0, 0.085 * edges_len[best_e]):
            edge_buckets[best_e].append(pt)

    fitted_lines: list[tuple[float, float, float]] = []
    for e in range(4):
        pts_e = np.asarray(edge_buckets[e], dtype=np.float32) if edge_buckets[e] else np.empty((0, 2), dtype=np.float32)
        thresh = max(3.5, 0.016 * edges_len[e])
        line = _fit_line_ransac_huber(pts_e, thresh)
        if line is None:
            p1, p2 = q0[e], q0[(e + 1) % 4]
            dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
            norm = max(1e-6, math.hypot(dx, dy))
            a, b = -dy / norm, dx / norm
            line = (a, b, -(a * float(p1[0]) + b * float(p1[1])))
        fitted_lines.append(line)

    corners = []
    for i in range(4):
        inter = _intersect_lines(fitted_lines[(i - 1) % 4], fitted_lines[i])
        if inter is None:
            return q0
        corners.append(inter)

    q_fit = order_corners_cw(np.asarray(corners, dtype=np.float32))
    if not cv2.isContourConvex(q_fit.reshape(-1, 1, 2)):
        return q0
    if (
        q_fit[:, 0].min() < -0.12 * w
        or q_fit[:, 0].max() > 1.12 * w
        or q_fit[:, 1].min() < -0.12 * h
        or q_fit[:, 1].max() > 1.12 * h
    ):
        return q0
    a0 = float(cv2.contourArea(q0))
    af = float(cv2.contourArea(q_fit))
    if a0 <= 1.0 or not (0.72 * a0 <= af <= 1.32 * a0):
        return q0

    ev = 240
    dst_ev = np.array([[0, 0], [ev - 1, 0], [ev - 1, ev - 1], [0, ev - 1]], dtype=np.float32)
    w0 = cv2.warpPerspective(gray_img, cv2.getPerspectiveTransform(q0, dst_ev), (ev, ev), flags=cv2.INTER_LINEAR).astype(np.float32)
    wf = cv2.warpPerspective(gray_img, cv2.getPerspectiveTransform(q_fit, dst_ev), (ev, ev), flags=cv2.INTER_LINEAR).astype(np.float32)
    m6 = int(round(ev * 0.06))
    sc0 = max(grid_score_fn(w0, 0, 0, ev - 1, ev - 1), grid_score_fn(w0, m6, m6, ev - 1 - m6, ev - 1 - m6))
    scf = max(grid_score_fn(wf, 0, 0, ev - 1, ev - 1), grid_score_fn(wf, m6, m6, ev - 1 - m6, ev - 1 - m6))
    return q_fit if scf >= sc0 - 2.0 else q0


def strict_checkerboard_alignment_score(
    gray_f: np.ndarray,
    gx0: int,
    gy0: int,
    gx1: int,
    gy1: int,
    check_outer_leak: bool = True,
) -> float:
    """Hàm mục tiêu căn chỉnh lưới 8×8 siêu tốc (vectorized hoàn toàn trên lưới 160×160, ~0.2ms):
    1. Tương phản 64 ô + bắt buộc cả 4 hàng/cột biên ngoài là caro thật (chặn trượt lên viền gỗ/mặt bàn!).
    2. Phạt độ phân tán IQR trong lòng 36 ô NỘI BỘ `[1:7, 1:7]` (chặn lệch nửa ô mà KHÔNG bị
       mặt bàn phẳng bên ngoài hưởng lợi!).
    3. Định lý bước nhảy 2 chiều (`min(light->dark, dark->light)`) trên TẤT CẢ 7 đường dọc + 7 đường ngang:
       - Đường lưới nội bộ thật: CẢ `sáng->tối` lẫn `tối->sáng` đều lớn => `min` LỚN!
       - Trượt 1 hàng/cột ra viền tối hoặc mặt bàn trắng: 1 trong 7 đường nội bộ rơi đúng mép ngoài bàn cờ,
         nơi 1 trong 2 chiều bước nhảy rơi về 0 => `min(bidir)` SỤP ĐỔ NGAY LẬP TỨC!
    4. Phạt rò rỉ caro ngay sát ngoài 4 cạnh (chống co thành 7×8).
    """
    h, w = gray_f.shape[:2]
    sw = (gx1 - gx0) / 8.0
    sh = (gy1 - gy0) / 8.0
    if sw < 14.0 or sh < 14.0:
        return -1e6

    if gx0 == 0 and gy0 == 0 and gx1 == w - 1 and gy1 == h - 1 and w == 160 and h == 160:
        g160 = gray_f
    else:
        roi = gray_f[max(0, gy0):min(h, gy1 + 1), max(0, gx0):min(w, gx1 + 1)]
        if roi.size < 64:
            return -1e6
        g160 = cv2.resize(roi, (160, 160), interpolation=cv2.INTER_AREA)

    blocks = g160.reshape(8, 20, 8, 20).transpose(0, 2, 1, 3)  # (8, 8, 20, 20)
    core = np.sort(blocks[:, :, 4:16, 4:16].reshape(8, 8, 144), axis=-1)
    q25 = core[:, :, 36]
    vals = core[:, :, 72]
    q75 = core[:, :, 108]
    iqrs = q75 - q25

    even_mask = ((np.arange(8)[:, None] + np.arange(8)[None, :]) % 2) == 0
    evens = vals[even_mask]
    odds = vals[~even_mask]
    med_e, med_o = float(np.median(evens)), float(np.median(odds))
    parity_diff = abs(med_e - med_o)
    if parity_diff < 5.0:
        return -50.0

    sign = 1.0 if med_e > med_o else -1.0
    even_sign = np.where(even_mask, 1.0, -1.0) * sign  # +1 ô sáng, -1 ô tối

    signed_h = (vals[:, :-1] - vals[:, 1:]) * even_sign[:, :-1]
    signed_v = (vals[:-1, :] - vals[1:, :]) * even_sign[:-1, :]
    consistency = 0.5 * (float(np.mean(signed_h > 10.0)) + float(np.mean(signed_v > 10.0)))

    # 1B. Kiểm định 4 hàng/cột biên ngoài:
    # - Nếu là VIỀN GỖ / MẶT BÀN TRẮNG (bề mặt phẳng, IQR thấp < 32) => phạt cực nặng (chặn dịch 1 hàng/cột)!
    # - Nếu là HÀNG 1 / HÀNG 8 CÓ QUÂN CỜ CAO CHE PHỦ (IQR cao >= 32) => chỉ phạt nhẹ (không cắt nhầm hàng quân!)
    edge_band = np.concatenate(
        [
            blocks[:, :, 2:6, 3:17].reshape(8, 8, -1),
            blocks[:, :, 14:18, 3:17].reshape(8, 8, -1),
        ],
        axis=-1,
    )
    vals_outer = np.median(edge_band, axis=-1)

    def _outer_line_contrast(v8: np.ndarray, s8: np.ndarray, iqr8: np.ndarray) -> tuple[float, float, float]:
        light_v = float(np.median(v8[s8 > 0]))
        dark_v = float(np.median(v8[s8 < 0]))
        c_diff = light_v - dark_v
        alt_ratio = float(np.mean(((v8[:-1] - v8[1:]) * s8[:-1]) > 7.0))
        med_iqr_row = float(np.median(iqr8))
        return c_diff, alt_ratio, med_iqr_row

    outer_pen = 0.0
    outer_alts = []
    for v8, s8, iqr8 in (
        (vals_outer[0, :], even_sign[0, :], iqrs[0, :]),
        (vals_outer[7, :], even_sign[7, :], iqrs[7, :]),
        (vals_outer[:, 0], even_sign[:, 0], iqrs[:, 0]),
        (vals_outer[:, 7], even_sign[:, 7], iqrs[:, 7]),
    ):
        cd, ar, row_iqr = _outer_line_contrast(v8, s8, iqr8)
        outer_alts.append(ar)
        # Trọng số phạt phụ thuộc độ phẳng hàng biên: viền/bàn phẳng -> 1.55x, hàng nhiều quân che -> 0.25x
        flat_weight = 1.55 if row_iqr < 38.0 else (0.65 if row_iqr < 52.0 else 0.25)
        min_req = 0.30 * parity_diff
        if cd < min_req:
            outer_pen += flat_weight * (min_req - cd)
        if ar < 0.55:
            outer_pen += (0.80 if row_iqr < 38.0 else 0.15) * parity_diff * (0.55 - ar)

    border_avg = float(np.mean(outer_alts))
    border_min = float(np.min(outer_alts))

    # 2. Within-square IQR CHỈ trên 36 ô NỘI BỘ [1:7, 1:7] -> mặt bàn phẳng bên ngoài KHÔNG thể gian lận giảm IQR!
    inner_iqrs = np.sort(iqrs[1:7, 1:7].ravel())
    clean_iqr = float(inner_iqrs[14])  # ~40th percentile of 36
    mid_iqr = float(np.median(iqrs[2:6, 1:7]))

    # 3. ĐỊNH LÝ BƯỚC NHẢY 2 CHIỀU SIÊU TỐC (không dùng nanpercentile!) TRÊN 7 ĐƯỜNG DỌC + 7 ĐƯỜNG NGANG
    left_s = np.median(blocks[:, :-1, 4:16, 14:18].reshape(8, 7, -1), axis=-1)
    right_s = np.median(blocks[:, 1:, 4:16, 2:6].reshape(8, 7, -1), axis=-1)
    v_raw = (left_s - right_s) * even_sign[:, :-1]  # (8, 7): chẵn/lẻ xen kẽ theo hàng!
    # 4 hàng chẵn (0,2,4,6) cùng 1 chiều chuyển, 4 hàng lẻ (1,3,5,7) cùng chiều chuyển ngược lại -> lấy phần tử lớn thứ 2 (idx=2/3)
    v_even_p65 = np.sort(v_raw[0::2, :], axis=0)[2]  # (7,)
    v_odd_p65 = np.sort(v_raw[1::2, :], axis=0)[2]   # (7,)
    bidir_v = np.minimum(v_even_p65, v_odd_p65)

    top_s = np.median(blocks[:-1, :, 14:18, 4:16].reshape(7, 8, -1), axis=-1)
    bot_s = np.median(blocks[1:, :, 2:6, 4:16].reshape(7, 8, -1), axis=-1)
    h_raw = (top_s - bot_s) * even_sign[:-1, :]  # (7, 8): chẵn/lẻ xen kẽ theo cột!
    h_even_p65 = np.sort(h_raw[:, 0::2], axis=1)[:, 2]  # (7,)
    h_odd_p65 = np.sort(h_raw[:, 1::2], axis=1)[:, 2]   # (7,)
    bidir_h = np.minimum(h_even_p65, h_odd_p65)

    edge_mean = 0.5 * (float(np.mean(bidir_v)) + float(np.mean(bidir_h)))
    # Dùng giá trị yếu thứ 2 trong 7 đường mỗi trục để chịu được 1 hàng biên (hàng 1 hoặc hàng 8) bị quân cao che dày!
    v_worst = float(np.sort(bidir_v)[1])
    h_worst = float(np.sort(bidir_h)[1])
    edge_score = 0.62 * edge_mean + 0.38 * min(v_worst, h_worst)

    # 4. Phạt rò rỉ caro ngay sát ngoài 4 cạnh (chống co thành 7 hàng/7 cột!)
    leak_pen = 0.0
    if check_outer_leak:
        def _strip_leak(strip_patch: np.ndarray, expected_signs: np.ndarray, horiz: bool) -> float:
            if strip_patch.size < 16:
                return 0.0
            st = cv2.resize(strip_patch, (160, 12) if horiz else (12, 160), interpolation=cv2.INTER_AREA)
            if horiz:
                arr = np.median(st.reshape(12, 8, 20)[:, :, 4:16].transpose(1, 0, 2).reshape(8, -1), axis=-1)
            else:
                arr = np.median(st.reshape(8, 20, 12)[:, 4:16, :].reshape(8, -1), axis=-1)
            ev_s = arr[expected_signs > 0]
            od_s = arr[expected_signs < 0]
            diff = float(np.median(ev_s)) - float(np.median(od_s))
            alt = float(np.mean(((arr[:-1] - arr[1:]) * expected_signs[:-1]) > 10.0))
            if diff > max(18.0, 0.36 * parity_diff) and alt >= 0.71:
                return 0.65 * diff * alt
            return 0.0

        if gy0 - 0.80 * sh >= 2:
            y0, y1 = int(round(gy0 - 0.75 * sh)), int(round(gy0 - 0.25 * sh))
            if y1 > y0:
                leak_pen += _strip_leak(gray_f[y0:y1, max(0, gx0):min(w, gx1 + 1)], -even_sign[0, :], True)
        if gy1 + 0.80 * sh <= h - 3:
            y0, y1 = int(round(gy1 + 0.25 * sh)), int(round(gy1 + 0.75 * sh))
            if y1 > y0:
                leak_pen += _strip_leak(gray_f[y0:y1, max(0, gx0):min(w, gx1 + 1)], -even_sign[7, :], True)
        if gx0 - 0.80 * sw >= 2:
            x0, x1 = int(round(gx0 - 0.75 * sw)), int(round(gx0 - 0.25 * sw))
            if x1 > x0:
                leak_pen += _strip_leak(gray_f[max(0, gy0):min(h, gy1 + 1), x0:x1], -even_sign[:, 0], False)
        if gx1 + 0.80 * sw <= w - 3:
            x0, x1 = int(round(gx1 + 0.25 * sw)), int(round(gx1 + 0.75 * sw))
            if x1 > x0:
                leak_pen += _strip_leak(gray_f[max(0, gy0):min(h, gy1 + 1), x0:x1], -even_sign[:, 7], False)

    base_parity = parity_diff * (0.20 + 0.45 * consistency + 0.22 * border_avg + 0.13 * border_min)
    return base_parity + edge_score - 1.15 * clean_iqr - 0.40 * mid_iqr - outer_pen - leak_pen


def _compute_alternating_gradient_profiles(gray_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính tín hiệu 1D `alt_x(x)` và `alt_y(y)` CHỈ NỔI ĐỈNH NHỌN TẠI ĐƯỜNG LƯỚI CARO THẬT:
    `alt_x(x) = min(P82(max(Gx, 0)), P82(max(-Gx, 0)))`
    - Đường lưới caro: vừa có đoạn tối->sáng (+), vừa có đoạn sáng->tối (-) => CẢ HAI đều lớn => ĐỈNH NHỌN!
    - Viền gỗ / bóng cạnh quân cờ: chỉ 1 chiều hoặc chỉ có trên 1-2 ô => một vế ~ 0 => BỊ TRIỆT TIÊU!
    """
    sm = cv2.GaussianBlur(gray_f, (3, 3), 0.7)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)

    pos_x = np.percentile(np.maximum(gx, 0.0), 82, axis=0)
    neg_x = np.percentile(np.maximum(-gx, 0.0), 82, axis=0)
    alt_x = np.minimum(pos_x, neg_x).astype(np.float32)

    pos_y = np.percentile(np.maximum(gy, 0.0), 82, axis=1)
    neg_y = np.percentile(np.maximum(-gy, 0.0), 82, axis=1)
    alt_y = np.minimum(pos_y, neg_y).astype(np.float32)

    # Làm mượt cực nhẹ (sigma=1.4px) để giữ nguyên độ nhọn ±2px của đường lưới
    alt_x = cv2.GaussianBlur(alt_x.reshape(1, -1), (7, 1), 1.4).ravel()
    alt_y = cv2.GaussianBlur(alt_y.reshape(1, -1), (7, 1), 1.4).ravel()

    if alt_x.max() > 1e-5:
        alt_x /= float(alt_x.max())
    if alt_y.max() > 1e-5:
        alt_y /= float(alt_y.max())
    return alt_x, alt_y


def _search_1d_grid_spans(
    alt_sig: np.ndarray,
    size: int,
    expected_a: int,
    expected_b: int,
    top_k: int = 12,
) -> list[tuple[float, int, int]]:
    """Tìm top khoảng [a, b] trên trục 1D bằng vectorized NumPy (< 2ms!)."""
    min_span = int(round(size * 0.44))
    max_span = int(round(size * 0.98))
    a_vals = np.arange(0, int(size * 0.42), 3, dtype=np.int32)
    b_vals = np.arange(int(size * 0.56), size, 3, dtype=np.int32)
    aa, bb = np.meshgrid(a_vals, b_vals, indexing="ij")
    span = bb - aa
    valid = (span >= min_span) & (span <= max_span)
    a_flat = aa[valid]
    b_flat = bb[valid]
    if len(a_flat) == 0:
        return [(0.0, expected_a, expected_b)]

    t9 = np.linspace(0.0, 1.0, 9, dtype=np.float32)[None, :]  # (1, 9)
    t8 = (np.arange(8, dtype=np.float32) + 0.5)[None, :] / 8.0  # (1, 8)
    idx = np.clip(np.round(a_flat[:, None] + (b_flat - a_flat)[:, None] * t9).astype(np.int32), 0, size - 1)
    mid = np.clip(np.round(a_flat[:, None] + (b_flat - a_flat)[:, None] * t8).astype(np.int32), 0, size - 1)

    vals_i = alt_sig[idx]
    vals_m = alt_sig[mid]
    scores = vals_i[:, 1:8].sum(axis=1) + 0.55 * (vals_i[:, 0] + vals_i[:, 8]) - 0.85 * vals_m.sum(axis=1)

    order = np.argsort(scores)[::-1]
    picked: list[tuple[float, int, int]] = []
    for k in order:
        a = int(a_flat[k])
        b = int(b_flat[k])
        if all(abs(a - pa) > 10 or abs(b - pb) > 10 for _, pa, pb in picked):
            picked.append((float(scores[k]), a, b))
            if len(picked) >= top_k:
                break

    exp_idx = np.clip(np.round(np.linspace(expected_a, expected_b, 9)).astype(int), 0, size - 1)
    exp_mid = np.clip(np.round(0.5 * (exp_idx[:-1] + exp_idx[1:])).astype(int), 0, size - 1)
    exp_sc = float(
        alt_sig[exp_idx[1:8]].sum()
        + 0.55 * (alt_sig[exp_idx[0]] + alt_sig[exp_idx[8]])
        - 0.85 * alt_sig[exp_mid].sum()
    )
    picked.append((exp_sc, expected_a, expected_b))
    return picked


def _estimate_deskew_padded(warped_bgr: np.ndarray, warp_size: int) -> np.ndarray | None:
    """Nắn thẳng góc nghiêng/xoay (2°–40°) dựa trên 2 họ đường thẳng trội HoughLinesP."""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    med = float(np.median(blur))
    edges = cv2.Canny(blur, int(max(15, 0.50 * med)), int(min(255, max(50, 1.30 * med))))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=32, minLineLength=38, maxLineGap=14)
    if lines is None or len(lines) < 12:
        return None

    hist = np.zeros(180, dtype=np.float32)
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = math.hypot(dx, dy)
        if length < 35.0:
            continue
        ang = (math.degrees(math.atan2(dy, dx)) + 180.0) % 180.0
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
    ah, av = (a1, a2) if min(a1, 180.0 - a1) <= min(a2, 180.0 - a2) else (a2, a1)
    if ah > 90.0:
        ah -= 180.0

    skew = max(abs(ah), abs(av - 90.0))
    if skew < 2.0 or skew > 40.0:
        return None

    uh = np.array([math.cos(math.radians(ah)), math.sin(math.radians(ah))], dtype=np.float64)
    uv = np.array([math.cos(math.radians(av)), math.sin(math.radians(av))], dtype=np.float64)
    if uv[1] < 0:
        uv = -uv

    B = np.column_stack([uh, uv])
    if abs(float(np.linalg.det(B))) < 0.5:
        return None

    A = np.linalg.inv(B)
    scale = 0.88 if skew >= 12.0 else 0.95
    A *= scale
    cx = (warp_size - 1) * 0.5
    cy = (warp_size - 1) * 0.5
    T0 = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T1 = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    M = np.eye(3, dtype=np.float64)
    M[:2, :2] = A
    return T1 @ M @ T0


def align_board_padded_8dof(
    preprocessed_bgr: np.ndarray,
    init_quad: np.ndarray,
    warp_size: int = 800,
    pad_frac: float = 0.14,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], str, dict[str, int]]:
    """Pipeline căn chỉnh 4 góc bàn cờ chính xác cao (Padded-Warp -> Alternating-Gradient Lattice
    -> Safe 8-DOF Coordinate-Descent Polish):
    1. Nắn phẳng có lề mở rộng `pad_frac=14%` quanh `init_quad` (nhờ vậy nếu YOLO-Seg cắt hụt
       1 hàng/cột mép, hàng/cột đó VẪN HIỆN ĐỦ trong khung để khôi phục lại!).
    2. Thử nắn thẳng góc nghiêng (`H_deskew`) nếu lưới bị xoay > 2°.
    3. Dò đúng lưới 8×8 thật bằng tín hiệu biên đổi dấu `alt_x / alt_y` + hàm mục tiêu
       `strict_checkerboard_alignment_score` (chặn lệch nửa ô, chặn bóng quân cờ, chặn 7×8).
    4. Vi chỉnh 4 góc độc lập đủ 8 bậc tự do (`8-DOF Coordinate Descent`) trên chính hàm mục tiêu
       `strict_checkerboard_alignment_score` để kéo từng góc lệch riêng lẻ về đúng tâm giao điểm!
    5. Nắn ảnh phẳng cuối cùng ra đúng `[0, 0, warp_size-1, warp_size-1]`.
    """
    q_in = order_corners_cw(init_quad)
    pad_px = float(warp_size - 1) * pad_frac
    dst_padded = np.array(
        [
            [pad_px, pad_px],
            [warp_size - 1 - pad_px, pad_px],
            [warp_size - 1 - pad_px, warp_size - 1 - pad_px],
            [pad_px, warp_size - 1 - pad_px],
        ],
        dtype=np.float32,
    )
    H_pad = cv2.getPerspectiveTransform(q_in, dst_padded).astype(np.float64)
    exp_a = int(round(pad_px))
    exp_b = int(round(warp_size - 1 - pad_px))

    def _find_best_rect_on_canvas(H_mat: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int], float]:
        w_bgr = cv2.warpPerspective(preprocessed_bgr, H_mat, (warp_size, warp_size), flags=cv2.INTER_CUBIC)
        g_f = cv2.cvtColor(w_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        alt_x, alt_y = _compute_alternating_gradient_profiles(g_f)

        x_cands = _search_1d_grid_spans(alt_x, warp_size, exp_a, exp_b, top_k=12)
        y_cands = _search_1d_grid_spans(alt_y, warp_size, exp_a, exp_b, top_k=12)
        max_xe = max((c[0] for c in x_cands), default=1.0)
        max_ye = max((c[0] for c in y_cands), default=1.0)
        min_xe = min((c[0] for c in x_cands), default=0.0)
        min_ye = min((c[0] for c in y_cands), default=0.0)
        rng_x = max(1e-3, max_xe - min_xe)
        rng_y = max(1e-3, max_ye - min_ye)

        best_sc = -1e9
        best_rect = (exp_a, exp_a, exp_b, exp_b)
        for xe, ax, bx in x_cands:
            sw = (bx - ax) / 8.0
            for ye, ay, by in y_cands:
                sh = (by - ay) / 8.0
                sq_ratio = min(sw, sh) / max(sw, sh, 1.0)
                if sq_ratio < 0.72:
                    continue
                align_sc = strict_checkerboard_alignment_score(g_f, ax, ay, bx, by, check_outer_leak=True)
                alt_norm = 0.5 * ((xe - min_xe) / rng_x + (ye - min_ye) / rng_y)
                drift_pen = (
                    abs(ax - exp_a) + abs(bx - exp_b) + abs(ay - exp_a) + abs(by - exp_b)
                ) / float(4 * warp_size)
                tot = align_sc + 24.0 * alt_norm + 16.0 * sq_ratio - 18.0 * drift_pen
                if tot > best_sc:
                    best_sc = tot
                    best_rect = (ax, ay, bx, by)
        return w_bgr, best_rect, best_sc

    warped_pad, rect_best, score_best = _find_best_rect_on_canvas(H_pad)
    H_work = H_pad
    method_tag = "alt_grad_lattice"

    # Kiểm tra nắn thẳng góc xoay nếu ảnh còn nghiêng > 2°
    H_deskew = _estimate_deskew_padded(warped_pad, warp_size)
    if H_deskew is not None:
        H_cand = H_deskew @ H_pad
        w_cand, rect_cand, score_cand = _find_best_rect_on_canvas(H_cand)
        if score_cand >= score_best + 5.0:
            H_work = H_cand
            warped_pad = w_cand
            rect_best = rect_cand
            score_best = score_cand
            method_tag = "deskew+alt_grad_lattice"

    # --- PHA VI CHỈNH 4 GÓC ĐỘC LẬP ĐỦ 8 BẬC TỰ DO (SAFE 8-DOF COORDINATE DESCENT) ---
    # Chạy trên bản sao nhỏ 240×240 của chính `warped_pad` bằng hàm mục tiêu `strict_checkerboard_alignment_score`!
    rx0, ry0, rx1, ry1 = rect_best
    cur_qw = np.array([[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]], dtype=np.float32)
    init_qw = cur_qw.copy()

    gray_pad = cv2.cvtColor(warped_pad, cv2.COLOR_BGR2GRAY)
    ev = 160
    dst_ev = np.array([[0, 0], [ev - 1, 0], [ev - 1, ev - 1], [0, ev - 1]], dtype=np.float32)
    sq_est = min((rx1 - rx0) / 8.0, (ry1 - ry0) / 8.0)
    max_drift = max(24.0, 0.58 * sq_est)

    def _eval_qw(qw: np.ndarray) -> float:
        if not cv2.isContourConvex(qw.reshape(-1, 1, 2)):
            return -1e9
        if float(np.max(np.linalg.norm(qw - init_qw, axis=1))) > max_drift:
            return -1e9
        if qw[:, 0].min() < -12 or qw[:, 0].max() > warp_size + 12 or qw[:, 1].min() < -12 or qw[:, 1].max() > warp_size + 12:
            return -1e9
        H_ev = cv2.getPerspectiveTransform(qw, dst_ev)
        w_ev = cv2.warpPerspective(gray_pad, H_ev, (ev, ev), flags=cv2.INTER_LINEAR).astype(np.float32)
        return strict_checkerboard_alignment_score(w_ev, 0, 0, ev - 1, ev - 1, check_outer_leak=False)

    cd_best = _eval_qw(cur_qw)
    cd_start = cd_best

    # Bước 1: dịch cả cạnh (4 cạnh x ±step) để chỉnh dịch chuyển tổng thể, rồi dịch riêng từng góc (8-DOF)
    edge_pairs = [(0, 1, 0.0, 1.0), (2, 3, 0.0, 1.0), (0, 3, 1.0, 0.0), (1, 2, 1.0, 0.0)]
    for step in (16.0, 7.0, 3.0, 1.5):
        for _ in range(2):
            improved = False
            # Dịch từng cạnh (Trên, Dưới, Trái, Phải)
            for i1, i2, ux, uy in edge_pairs:
                for sgn in (1.0, -1.0):
                    cand = cur_qw.copy()
                    cand[i1, 0] += sgn * step * ux
                    cand[i1, 1] += sgn * step * uy
                    cand[i2, 0] += sgn * step * ux
                    cand[i2, 1] += sgn * step * uy
                    sc = _eval_qw(cand)
                    if sc > cd_best + 0.6:
                        cd_best = sc
                        cur_qw = cand
                        improved = True
            # Dịch riêng từng góc (8 bậc tự do — sửa triệt để lệch phối cảnh 1 góc!)
            for ci in range(4):
                for dx, dy in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)):
                    cand = cur_qw.copy()
                    cand[ci, 0] += dx
                    cand[ci, 1] += dy
                    sc = _eval_qw(cand)
                    if sc > cd_best + 0.6:
                        cd_best = sc
                        cur_qw = cand
                        improved = True
            if not improved:
                break

    if cd_best > cd_start + 1.5:
        method_tag = f"{method_tag}+polish8dof"
        final_qw = cur_qw
    else:
        final_qw = init_qw

    # Nắn ảnh phẳng cuối cùng sao cho 4 góc lưới 8×8 nằm CHÍNH XÁC tại [0, 0, warp_size-1, warp_size-1]
    dst_full = np.array(
        [[0, 0], [warp_size - 1, 0], [warp_size - 1, warp_size - 1], [0, warp_size - 1]],
        dtype=np.float32,
    )
    H_crop = cv2.getPerspectiveTransform(final_qw, dst_full).astype(np.float64)
    H_final = H_crop @ H_work
    warped_final = cv2.warpPerspective(preprocessed_bgr, H_final, (warp_size, warp_size), flags=cv2.INTER_CUBIC)
    final_bounds = (0, 0, warp_size - 1, warp_size - 1)

    # Cổng an toàn chống sụp parity trên ảnh góc quá thấp/lóa cực mạnh: so sánh với đúng init_quad (YOLO 4-line fit)
    def _simple_parity(bgr: np.ndarray) -> float:
        gg = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (160, 160), interpolation=cv2.INTER_AREA)
        bl = gg.reshape(8, 20, 8, 20).transpose(0, 2, 1, 3)[:, :, 4:16, 4:16].reshape(8, 8, -1)
        m = np.median(bl, axis=-1)
        em = ((np.arange(8)[:, None] + np.arange(8)[None, :]) % 2) == 0
        return abs(float(np.median(m[em])) - float(np.median(m[~em])))

    if _simple_parity(warped_final) < 12.0:
        H_fallback = cv2.getPerspectiveTransform(q_in, dst_full).astype(np.float64)
        w_fb = cv2.warpPerspective(preprocessed_bgr, H_fallback, (warp_size, warp_size), flags=cv2.INTER_CUBIC)
        if _simple_parity(w_fb) > _simple_parity(warped_final) + 4.0:
            H_final = H_fallback
            warped_final = w_fb
            method_tag = "init_quad_safe_fallback"

    # Đếm nhanh số đường lưới ngang/dọc rõ nét để hiển thị metadata
    g_fin = cv2.cvtColor(warped_final, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ax_f, ay_f = _compute_alternating_gradient_profiles(g_fin)
    idx9 = np.clip(np.round(np.linspace(0, warp_size - 1, 9)).astype(int), 0, warp_size - 1)
    v_strong = int(np.sum(ax_f[idx9[1:8]] > 0.25))
    h_strong = int(np.sum(ay_f[idx9[1:8]] > 0.25))

    return H_final, warped_final, final_bounds, method_tag, {"vertical": v_strong, "horizontal": h_strong}


def polish_corners_micro_8dof(
    preprocessed_bgr: np.ndarray,
    pose_quad: np.ndarray,
    warp_size: int = 800,
    pad_frac: float = 0.08,
    max_drift_sq: float = 0.28,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], str, dict[str, int], float]:
    """Vi chỉnh siêu tốc (~30ms) 4 góc từ mô hình YOLO-Pose bằng Coordinate Descent 8-DOF có biên an toàn chặt:
    - Do YOLO-Pose đã đặt 4 góc rất gần 4 góc thật của lưới 8×8, chỉ cho phép mỗi góc trượt tối đa
      `max_drift_sq = 0.28` ô cờ (~22px) -> KHÔNG BAO GIỜ có thể nhảy lệch 1 hàng/cột hay trượt ra viền gỗ!
    - Kéo sắc nét từng sai số nhỏ 5–18px về đúng ranh giới ô cờ dựa trên `strict_checkerboard_alignment_score`.
    Trả về (H_final, warped_final, final_bounds, method_tag, line_counts, final_align_score).
    """
    q_in = order_corners_cw(pose_quad)
    pad_px = float(warp_size - 1) * pad_frac
    dst_pad = np.array(
        [
            [pad_px, pad_px],
            [warp_size - 1 - pad_px, pad_px],
            [warp_size - 1 - pad_px, warp_size - 1 - pad_px],
            [pad_px, warp_size - 1 - pad_px],
        ],
        dtype=np.float32,
    )
    H_pad = cv2.getPerspectiveTransform(q_in, dst_pad).astype(np.float64)
    warped_pad = cv2.warpPerspective(preprocessed_bgr, H_pad, (warp_size, warp_size), flags=cv2.INTER_LINEAR)
    gray_pad = cv2.cvtColor(warped_pad, cv2.COLOR_BGR2GRAY)

    init_qw = dst_pad.copy()
    cur_qw = init_qw.copy()
    sq_est = (warp_size - 1 - 2.0 * pad_px) / 8.0
    max_drift = max(14.0, max_drift_sq * sq_est)

    ev = 160
    dst_ev = np.array([[0, 0], [ev - 1, 0], [ev - 1, ev - 1], [0, ev - 1]], dtype=np.float32)

    def _eval_qw(qw: np.ndarray) -> float:
        if not cv2.isContourConvex(qw.reshape(-1, 1, 2)):
            return -1e9
        if float(np.max(np.linalg.norm(qw - init_qw, axis=1))) > max_drift:
            return -1e9
        H_ev = cv2.getPerspectiveTransform(qw, dst_ev)
        w_ev = cv2.warpPerspective(gray_pad, H_ev, (ev, ev), flags=cv2.INTER_LINEAR).astype(np.float32)
        return strict_checkerboard_alignment_score(w_ev, 0, 0, ev - 1, ev - 1, check_outer_leak=False)

    cd_start = _eval_qw(cur_qw)
    cd_best = cd_start

    edge_pairs = [(0, 1, 0.0, 1.0), (2, 3, 0.0, 1.0), (0, 3, 1.0, 0.0), (1, 2, 1.0, 0.0)]
    for step in (10.0, 4.5, 2.0):
        for _ in range(2):
            improved = False
            for i1, i2, ux, uy in edge_pairs:
                for sgn in (1.0, -1.0):
                    cand = cur_qw.copy()
                    cand[i1, 0] += sgn * step * ux
                    cand[i1, 1] += sgn * step * uy
                    cand[i2, 0] += sgn * step * ux
                    cand[i2, 1] += sgn * step * uy
                    sc = _eval_qw(cand)
                    if sc > cd_best + 0.8:
                        cd_best = sc
                        cur_qw = cand
                        improved = True
            for ci in range(4):
                for dx, dy in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)):
                    cand = cur_qw.copy()
                    cand[ci, 0] += dx
                    cand[ci, 1] += dy
                    sc = _eval_qw(cand)
                    if sc > cd_best + 0.8:
                        cd_best = sc
                        cur_qw = cand
                        improved = True
            if not improved:
                break

    if cd_best > cd_start + 2.0:
        final_qw = cur_qw
        method_tag = "pose4+micro8dof"
    else:
        final_qw = init_qw
        method_tag = "pose4_direct"

    dst_full = np.array(
        [[0, 0], [warp_size - 1, 0], [warp_size - 1, warp_size - 1], [0, warp_size - 1]],
        dtype=np.float32,
    )
    H_crop = cv2.getPerspectiveTransform(final_qw, dst_full).astype(np.float64)
    H_final = H_crop @ H_pad
    warped_final = cv2.warpPerspective(preprocessed_bgr, H_final, (warp_size, warp_size), flags=cv2.INTER_CUBIC)
    final_bounds = (0, 0, warp_size - 1, warp_size - 1)

    g_fin = cv2.cvtColor(warped_final, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ax_f, ay_f = _compute_alternating_gradient_profiles(g_fin)
    idx9 = np.clip(np.round(np.linspace(0, warp_size - 1, 9)).astype(int), 0, warp_size - 1)
    v_strong = int(np.sum(ax_f[idx9[1:8]] > 0.25))
    h_strong = int(np.sum(ay_f[idx9[1:8]] > 0.25))

    return H_final, warped_final, final_bounds, method_tag, {"vertical": v_strong, "horizontal": h_strong}, float(cd_best)


def detect_chess_xcorners_multiscale(gray_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bộ phát hiện X-Corner bất biến góc xoay ChESS (Bennett & Lasenby) cho chế độ Thuần XLA."""
    h, w = gray_u8.shape[:2]
    gray_f = cv2.GaussianBlur(gray_u8.astype(np.float32), (3, 3), 0.8)
    center_sm = cv2.boxFilter(gray_f, cv2.CV_32F, (5, 5))

    best_resp = np.zeros((h, w), dtype=np.float32)
    for radius in (5.0, 9.0):
        r_int = int(math.ceil(radius)) + 2
        if 2 * r_int + 4 >= min(h, w):
            continue
        offsets = np.round(_CHESS_RING_UNIT * radius).astype(np.int32)
        ring = np.empty((16, h - 2 * r_int, w - 2 * r_int), dtype=np.float32)
        for k in range(16):
            ox, oy = int(offsets[k, 0]), int(offsets[k, 1])
            ring[k] = gray_f[r_int + oy:h - r_int + oy, r_int + ox:w - r_int + ox]

        sr = np.zeros_like(ring[0])
        for k in range(4):
            sr += np.abs((ring[k] + ring[k + 8]) - (ring[k + 4] + ring[k + 12]))
        dr = np.zeros_like(ring[0])
        for k in range(8):
            dr += np.abs(ring[k] - ring[k + 8])
        mr = np.abs(ring.mean(axis=0) - center_sm[r_int:h - r_int, r_int:w - r_int])

        resp = sr - dr - 8.0 * mr
        best_resp[r_int:h - r_int, r_int:w - r_int] = np.maximum(
            best_resp[r_int:h - r_int, r_int:w - r_int],
            resp,
        )

    k_nms = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    loc_max = cv2.dilate(best_resp, k_nms)
    thresh = max(36.0, float(np.percentile(best_resp[best_resp > 0], 92)) * 0.45) if np.any(best_resp > 0) else 36.0
    peaks = (best_resp == loc_max) & (best_resp >= thresh)
    ys, xs = np.nonzero(peaks)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)

    scores = best_resp[ys, xs].astype(np.float32)
    order = np.argsort(scores)[::-1][:160]
    pts = np.column_stack([xs[order].astype(np.float32), ys[order].astype(np.float32)])
    return pts, scores[order]


def propose_quads_from_chess_xcorners(
    preprocessed_bgr: np.ndarray,
    hull_to_quad_fn: Callable[[np.ndarray], np.ndarray | None],
) -> list[np.ndarray]:
    """Đề xuất tứ giác 4 góc bàn cờ cho chế độ Thuần XLA từ cụm ChESS X-Corner + Hough đa kênh."""
    h, w = preprocessed_bgr.shape[:2]
    scale = min(1.0, 560.0 / float(max(h, w)))
    sw_i, sh_i = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    small_bgr = cv2.resize(preprocessed_bgr, (sw_i, sh_i), interpolation=cv2.INTER_AREA) if scale < 1.0 else preprocessed_bgr
    small_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    pts_g, sc_g = detect_chess_xcorners_multiscale(small_gray)
    pts_a, sc_a = detect_chess_xcorners_multiscale(lab[:, :, 1])
    if len(pts_a) > 0:
        all_pts = np.vstack([pts_g, pts_a]) if len(pts_g) > 0 else pts_a
    else:
        all_pts = pts_g

    if len(all_pts) < 12:
        return []

    rad = max(28.0, 0.14 * float(min(sh_i, sw_i)))
    dmat = np.hypot(all_pts[:, 0:1] - all_pts[None, :, 0], all_pts[:, 1:2] - all_pts[None, :, 1])
    density = (dmat <= rad).sum(axis=1)
    core_mask = density >= 3
    if int(core_mask.sum()) < 10:
        core_mask = density >= 2
    core_idx = np.nonzero(core_mask)[0]
    if len(core_idx) < 8:
        return []

    visited = set()
    best_comp: list[int] = []
    link_rad = 1.45 * rad
    for start in core_idx:
        si = int(start)
        if si in visited:
            continue
        comp = []
        queue = [si]
        visited.add(si)
        while queue:
            cur = queue.pop()
            comp.append(cur)
            nbrs = np.nonzero((dmat[cur] <= link_rad) & core_mask)[0]
            for nb in nbrs:
                ni = int(nb)
                if ni not in visited:
                    visited.add(ni)
                    queue.append(ni)
        if len(comp) > len(best_comp):
            best_comp = comp

    if len(best_comp) < 8:
        return []

    cluster = all_pts[best_comp]
    cluster_orig = cluster / float(scale)
    proposals: list[np.ndarray] = []

    base_q = hull_to_quad_fn(cluster_orig)
    if base_q is not None and cv2.isContourConvex(base_q.reshape(-1, 1, 2)):
        center = base_q.mean(axis=0)
        for expand in (1.16, 1.28, 1.38, 1.50):
            q_exp = center + (base_q - center) * expand
            q_exp[:, 0] = np.clip(q_exp[:, 0], 0, w - 1)
            q_exp[:, 1] = np.clip(q_exp[:, 1], 0, h - 1)
            q_exp = order_corners_cw(q_exp)
            if cv2.isContourConvex(q_exp.reshape(-1, 1, 2)):
                proposals.append(q_exp)

    rect = cv2.minAreaRect(cluster_orig.astype(np.float32))
    box = cv2.boxPoints(rect).astype(np.float32)
    box_c = box.mean(axis=0)
    for expand in (1.15, 1.28, 1.40):
        q_r = box_c + (box - box_c) * expand
        q_r[:, 0] = np.clip(q_r[:, 0], 0, w - 1)
        q_r[:, 1] = np.clip(q_r[:, 1], 0, h - 1)
        q_r = order_corners_cw(q_r)
        if cv2.isContourConvex(q_r.reshape(-1, 1, 2)):
            proposals.append(q_r)

    x_min = max(0, int(cluster[:, 0].min() - 0.35 * (cluster[:, 0].max() - cluster[:, 0].min() + 30)))
    x_max = min(sw_i, int(cluster[:, 0].max() + 0.35 * (cluster[:, 0].max() - cluster[:, 0].min() + 30)))
    y_min = max(0, int(cluster[:, 1].min() - 0.35 * (cluster[:, 1].max() - cluster[:, 1].min() + 30)))
    y_max = min(sh_i, int(cluster[:, 1].max() + 0.35 * (cluster[:, 1].max() - cluster[:, 1].min() + 30)))
    if (x_max - x_min) >= 60 and (y_max - y_min) >= 60:
        roi_g = small_gray[y_min:y_max, x_min:x_max]
        roi_blur = cv2.GaussianBlur(roi_g, (3, 3), 0)
        med = float(np.median(roi_blur))
        edges = cv2.Canny(roi_blur, int(max(12, 0.45 * med)), int(min(255, max(45, 1.25 * med))))
        edges_a = cv2.Canny(cv2.GaussianBlur(lab[y_min:y_max, x_min:x_max, 1], (3, 3), 0), 20, 65)
        edges = cv2.bitwise_or(edges, edges_a)

        min_len = max(24, int(min(x_max - x_min, y_max - y_min) * 0.16))
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=32, minLineLength=min_len, maxLineGap=14)
        if lines is not None and len(lines) >= 10:
            segs = lines.reshape(-1, 4).astype(np.float32)
            angs = (np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) + 180.0) % 180.0
            lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
            hist = np.zeros(180, dtype=np.float32)
            for a, l in zip(angs, lens):
                hist[int(round(a)) % 180] += l
            ext = np.concatenate([hist[-6:], hist, hist[:6]])
            sm_h = cv2.GaussianBlur(ext.reshape(1, -1), (9, 1), 2.0).ravel()[6:-6]
            best_pair, best_v = None, -1.0
            for a1 in range(180):
                for delta in range(55, 126):
                    a2 = (a1 + delta) % 180
                    sc = min(float(sm_h[a1]), float(sm_h[a2])) + 0.3 * (float(sm_h[a1]) + float(sm_h[a2]))
                    if sc > best_v:
                        best_v = sc
                        best_pair = (float(a1), float(a2))

            if best_pair is not None:
                def _adist(arr: np.ndarray, t: float) -> np.ndarray:
                    d = np.abs(arr - t)
                    return np.minimum(d, 180.0 - d)

                fam1 = segs[_adist(angs, best_pair[0]) <= 18.0]
                fam2 = segs[_adist(angs, best_pair[1]) <= 18.0]
                if len(fam1) >= 4 and len(fam2) >= 4:
                    def _extreme_lines(fam: np.ndarray, ang_deg: float):
                        rad_n = math.radians(ang_deg + 90.0)
                        nx, ny = math.cos(rad_n), math.sin(rad_n)
                        mids = 0.5 * (fam[:, :2] + fam[:, 2:4])
                        proj = mids[:, 0] * nx + mids[:, 1] * ny
                        p_lo = float(np.percentile(proj, 5))
                        p_hi = float(np.percentile(proj, 95))
                        tol = max(6.0, 0.06 * max(10.0, p_hi - p_lo))
                        lo_segs = fam[np.abs(proj - p_lo) <= tol]
                        hi_segs = fam[np.abs(proj - p_hi) <= tol]
                        if len(lo_segs) == 0 or len(hi_segs) == 0:
                            return None
                        lo_pts = np.vstack([lo_segs[:, :2], lo_segs[:, 2:4]])
                        hi_pts = np.vstack([hi_segs[:, :2], hi_segs[:, 2:4]])

                        def _fit_s(pts: np.ndarray) -> tuple[float, float, float]:
                            if len(pts) == 2:
                                dx, dy = float(pts[1, 0] - pts[0, 0]), float(pts[1, 1] - pts[0, 1])
                                nm = max(1e-6, math.hypot(dx, dy))
                                a, b = -dy / nm, dx / nm
                                return (a, b, -(a * float(pts[0, 0]) + b * float(pts[0, 1])))
                            vx, vy, x0, y0 = cv2.fitLine(pts.reshape(-1, 1, 2), cv2.DIST_L1, 0, 0.01, 0.01).ravel()
                            nm = max(1e-6, math.hypot(float(vx), float(vy)))
                            a, b = -float(vy) / nm, float(vx) / nm
                            return (a, b, -(a * float(x0) + b * float(y0)))

                        return _fit_s(lo_pts), _fit_s(hi_pts)

                    ex1 = _extreme_lines(fam1, best_pair[0])
                    ex2 = _extreme_lines(fam2, best_pair[1])
                    if ex1 is not None and ex2 is not None:
                        raw_c = [
                            _intersect_lines(ex1[0], ex2[0]),
                            _intersect_lines(ex1[0], ex2[1]),
                            _intersect_lines(ex1[1], ex2[1]),
                            _intersect_lines(ex1[1], ex2[0]),
                        ]
                        if all(c is not None for c in raw_c):
                            q_roi = np.asarray(raw_c, dtype=np.float32)
                            q_full = (q_roi + np.array([x_min, y_min], dtype=np.float32)) / float(scale)
                            q_full[:, 0] = np.clip(q_full[:, 0], 0, w - 1)
                            q_full[:, 1] = np.clip(q_full[:, 1], 0, h - 1)
                            q_full = order_corners_cw(q_full)
                            if cv2.isContourConvex(q_full.reshape(-1, 1, 2)):
                                proposals.append(q_full)

    return proposals


def backproject_grid_corners(H: np.ndarray, grid_bounds: tuple[int, int, int, int]) -> np.ndarray | None:
    """Chiếu ngược chính xác 4 góc của khung lưới 8×8 về hệ tọa độ ảnh gốc qua H^{-1}."""
    try:
        H_inv = np.linalg.inv(H.astype(np.float64))
    except np.linalg.LinAlgError:
        return None
    gx0, gy0, gx1, gy1 = grid_bounds
    pts_warp = np.array([[gx0, gy0], [gx1, gy0], [gx1, gy1], [gx0, gy1]], dtype=np.float32).reshape(-1, 1, 2)
    pts_orig = cv2.perspectiveTransform(pts_warp, H_inv).reshape(4, 2)
    if not np.all(np.isfinite(pts_orig)):
        return None
    q = order_corners_cw(pts_orig)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return None
    return q
