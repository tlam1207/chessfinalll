"""Tiền xử lý ảnh chọn lọc cho dự án nhận diện cờ vua (từ Giáo trình XLA):
- Chương 3 (CT 3.6): Lọc Bilateral khử nhiễu hạt nhưng vẫn giữ sắc nét biên cạnh bàn cờ & quân cờ.
- Chương 2 (CT 2.16, 2.18) & Chương 5 (CT 5.5): Cân bằng tương phản cục bộ CLAHE chỉ trên kênh L (LAB)
  để chống bóng đổ/ánh sáng không đều mà KHÔNG làm lệch màu quân cờ.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    enable_denoise: bool = True
    enable_clahe: bool = True
    enable_auto_wb: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    denoise_d: int = 5
    denoise_sigma_color: float = 35.0
    denoise_sigma_space: float = 35.0


@dataclass
class LightingMetrics:
    mean_luminance: float
    contrast_std: float
    overexposed_ratio: float
    underexposed_ratio: float
    condition: str  # "normal", "dark", "bright", "low_contrast"

    def to_dict(self) -> dict[str, float | str]:
        return {
            "mean_luminance": round(self.mean_luminance, 1),
            "contrast_std": round(self.contrast_std, 1),
            "overexposed_ratio": round(self.overexposed_ratio, 4),
            "underexposed_ratio": round(self.underexposed_ratio, 4),
            "condition": self.condition,
        }


def analyze_lighting_quality(image_bgr: np.ndarray) -> LightingMetrics:
    """Đánh giá độ sáng và độ tương phản trên kênh độ sáng L (không gian màu LAB)."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    mean_l = float(np.mean(l_ch))
    std_l = float(np.std(l_ch))
    over_ratio = float(np.mean(l_ch > 245))
    under_ratio = float(np.mean(l_ch < 20))

    if mean_l < 65 or under_ratio > 0.35:
        cond = "dark"
    elif mean_l > 215 or over_ratio > 0.30:
        cond = "bright"
    elif std_l < 28:
        cond = "low_contrast"
    else:
        cond = "normal"

    return LightingMetrics(
        mean_luminance=mean_l,
        contrast_std=std_l,
        overexposed_ratio=over_ratio,
        underexposed_ratio=under_ratio,
        condition=cond,
    )


def preprocess_image(image_bgr: np.ndarray, config: PreprocessConfig | None = None) -> np.ndarray:
    """Tiền xử lý chọn lọc: Lọc Bilateral (Ch. 3) + CLAHE trên kênh độ sáng L của LAB (Ch. 2 & 5)."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Ảnh đầu vào rỗng hoặc không hợp lệ.")

    cfg = config or PreprocessConfig()
    out = image_bgr.copy()

    if cfg.enable_denoise:
        out = cv2.bilateralFilter(
            out,
            d=cfg.denoise_d,
            sigmaColor=cfg.denoise_sigma_color,
            sigmaSpace=cfg.denoise_sigma_space,
        )

    if cfg.enable_clahe or cfg.enable_auto_wb:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)

        # Khử ám màu đèn vàng/xanh có điều kiện (Ch. 5 — không gian màu LAB):
        # Chỉ kích hoạt nhẹ (45%) khi độ lệch màu tổng thể > 16.0 để không làm sai màu ảnh đã chuẩn
        if cfg.enable_auto_wb:
            mean_a = float(np.mean(a_ch)) - 128.0
            mean_b = float(np.mean(b_ch)) - 128.0
            cast_mag = float(np.hypot(mean_a, mean_b))
            if cast_mag > 16.0:
                strength = min(0.45, (cast_mag - 16.0) / 30.0 * 0.45)
                a_ch = np.clip(a_ch.astype(np.float32) - mean_a * strength, 0, 255).astype(np.uint8)
                b_ch = np.clip(b_ch.astype(np.float32) - mean_b * strength, 0, 255).astype(np.uint8)

        if cfg.enable_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=cfg.clahe_clip_limit,
                tileGridSize=(cfg.clahe_tile_grid, cfg.clahe_tile_grid),
            )
            l_ch = clahe.apply(l_ch)

        out = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    return out
