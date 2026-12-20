"""Kiểm thử độ ổn định của hệ thống dưới nhiều trạng thái bàn cờ (4->32 quân)
và nhiều điều kiện ánh sáng / nhiễu khác nhau (tối, sáng lóa, bóng đổ, nhiễu hạt, tương phản thấp).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.vision_pipeline import ChessVisionPipeline


def apply_condition(img_bgr: np.ndarray, condition: str) -> np.ndarray:
    img = img_bgr.astype(np.float32)
    if condition == "normal":
        return img_bgr.copy()
    if condition == "dark":
        return np.clip(img * 0.50, 0, 255).astype(np.uint8)
    if condition == "bright_glare":
        return np.clip(img * 1.25 + 45.0, 0, 255).astype(np.uint8)
    if condition == "shadow_gradient":
        h, w = img.shape[:2]
        grad = np.linspace(0.45, 1.15, w, dtype=np.float32)[None, :, None]
        return np.clip(img * grad, 0, 255).astype(np.uint8)
    if condition == "gaussian_noise":
        rng = np.random.default_rng(123)
        noise = rng.normal(0.0, 16.0, size=img.shape).astype(np.float32)
        return np.clip(img + noise, 0, 255).astype(np.uint8)
    if condition == "low_contrast":
        mean = float(np.mean(img))
        return np.clip((img - mean) * 0.55 + mean, 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown condition: {condition}")


def square_agreement(ref_map: dict[str, str], pred_map: dict[str, str]) -> float:
    """Tính tỉ lệ khớp chính xác trên cả 64 ô giữa trạng thái chuẩn (normal) và điều kiện nhiễu."""
    matches = 0
    for f in "abcdefgh":
        for r in "12345678":
            sq = f + r
            if ref_map.get(sq) == pred_map.get(sq):
                matches += 1
    return matches / 64.0


def main() -> None:
    pose_path = PROJECT_ROOT / "models" / "chess_board_pose_4corners.pt"
    seg_path = PROJECT_ROOT / "models" / "chess_board_seg.pt"
    pipe = ChessVisionPipeline(
        pose_path if pose_path.exists() else seg_path,
        PROJECT_ROOT / "models" / "chess_pieces_s4k.pt",
        aux_piece_model_path=PROJECT_ROOT / "models" / "chess_pieces_s3k_topdown.pt",
        fallback_board_model_path=seg_path,
    )
    samples = sorted((PROJECT_ROOT / "sample_images").glob("*.jpg"))
    conditions = ["normal", "dark", "bright_glare", "shadow_gradient", "gaussian_noise", "low_contrast"]

    # Baseline on normal condition
    baselines: dict[str, tuple[dict[str, str], str]] = {}
    for p in samples:
        img = cv2.imread(str(p))
        res = pipe.analyze(img, orientation="auto")
        baselines[p.name] = (res.piece_map, res.orientation_used)

    report: dict[str, dict] = {}
    print(f"{'Điều kiện ánh sáng':20s} | {'Bàn cờ OK':10s} | {'Khớp 64 ô TB':13s} | {'TB thời gian (ms)':17s}")
    print("-" * 70)

    for cond in conditions:
        board_ok = 0
        agreements = []
        times = []
        details = []

        for p in samples:
            img = cv2.imread(str(p))
            mod = apply_condition(img, cond)
            ref_map, ref_orient = baselines[p.name]
            res = pipe.analyze(mod, orientation=ref_orient)
            if res.success:
                board_ok += 1
            agr = square_agreement(ref_map, res.piece_map) if res.success else 0.0
            agreements.append(agr)
            times.append(res.processing_ms)
            details.append(
                {
                    "image": p.name,
                    "board_ok": res.success,
                    "board_conf": round(res.board_confidence, 4),
                    "piece_count": len(res.piece_map),
                    "ref_piece_count": len(ref_map),
                    "square_agreement": round(agr, 4),
                    "processing_ms": round(res.processing_ms, 1),
                }
            )

        avg_agr = float(np.mean(agreements)) * 100.0
        avg_ms = float(np.mean(times))
        print(f"{cond:20s} | {board_ok:2d}/{len(samples):<7d} | {avg_agr:11.2f}% | {avg_ms:15.1f}")
        report[cond] = {
            "board_detected": f"{board_ok}/{len(samples)}",
            "avg_square_agreement_pct": round(avg_agr, 2),
            "avg_processing_ms": round(avg_ms, 1),
            "details": details,
        }

    out_path = PROJECT_ROOT / "outputs" / "lighting_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu báo cáo kiểm thử ánh sáng tại: {out_path}")


if __name__ == "__main__":
    main()
