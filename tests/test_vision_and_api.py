"""Kiểm thử tích hợp cho pipeline thị giác (Nhận diện bàn cờ + Nhận diện quân cờ)
và API kiểm tra tính hợp lệ của nước đi giữa 2 ảnh.
"""

import json
from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.app import app, get_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "sample_images"
DEMOS_DIR = SAMPLES_DIR / "demos"


def test_vision_pipeline_all_sample_states():
    pipe = get_pipeline()
    samples = sorted(SAMPLES_DIR.glob("*.jpg"))
    assert len(samples) >= 5, "Cần có ít nhất 5 ảnh mẫu đa trạng thái."

    for img_path in samples:
        img = cv2.imread(str(img_path))
        res = pipe.analyze(img, orientation="auto")
        assert res.success, f"Nhận diện bàn cờ thất bại ở {img_path.name}: {res.report.to_dict()}"
        assert res.board_confidence >= 0.70
        assert len(res.piece_map) > 0, f"Không nhận diện được quân nào ở {img_path.name}"


def test_vision_error_handling_no_board():
    pipe = get_pipeline()
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    res = pipe.analyze(noise)
    assert not res.success
    err_codes = [e["code"] for e in res.report.to_dict()["errors"]]
    assert "E_BOARD_NOT_FOUND" in err_codes


def test_fastapi_endpoints_end_to_end():
    client = TestClient(app)

    assert client.get("/").status_code == 200

    info = client.get("/api/info").json()
    assert info["board_model"]["task"] in ("pose", "segment")
    assert info["piece_model"]["num_classes"] == 12
    assert info["piece_model"]["ensemble"] is True

    # 1. Phân tích ảnh mẫu full 32 quân (tự động — Hybrid, Model-only & XLA-only)
    r_an = client.post("/api/analyze", data={"sample_name": "06_opening_full_32pcs.jpg", "board_method": "hybrid"})
    assert r_an.status_code == 200
    body = r_an.json()
    assert body["vision"]["success"] is True
    assert body["vision"]["corner_mode"] == "auto"
    assert body["vision"]["board_method_used"] == "hybrid"
    assert body["vision"]["piece_count"] == 32
    assert body["images"]["original"].startswith("data:image/jpeg;base64,")
    assert body["images"]["warped_grid"].startswith("data:image/jpeg;base64,")

    r_mod = client.post("/api/analyze", data={"sample_name": "06_opening_full_32pcs.jpg", "board_method": "model_only"}).json()
    assert r_mod["vision"]["success"] is True and r_mod["vision"]["board_method_used"] == "model_only"

    r_xla = client.post("/api/analyze", data={"sample_name": "06_opening_full_32pcs.jpg", "board_method": "xla_only"}).json()
    assert r_xla["vision"]["success"] is True and r_xla["vision"]["board_method_used"] == "xla_only"
    assert r_xla["vision"]["piece_count"] == 32

    # 2. Kiểm thử chế độ Chỉnh tay 4 góc (khóa đúng 4 góc người dùng chọn, không bị Hough cắt đè)
    auto_corners = body["vision"]["corners"]
    r_man = client.post(
        "/api/analyze",
        data={
            "sample_name": "06_opening_full_32pcs.jpg",
            "manual_corners": json.dumps(auto_corners),
        },
    )
    assert r_man.status_code == 200
    man_body = r_man.json()
    assert man_body["vision"]["success"] is True
    assert man_body["vision"]["corner_mode"] == "manual"
    assert man_body["vision"]["grid_method"] == "manual_corners_exact"
    assert man_body["vision"]["grid_bounds"] == [0, 0, 799, 799]

    # 3. Phân tích ảnh mẫu bộ cờ kim loại Vàng-Bạc (26 quân)
    r_vb = client.post("/api/analyze", data={"sample_name": "07_vang_bac_26pcs.jpg"})
    assert r_vb.status_code == 200
    vb_body = r_vb.json()
    assert vb_body["vision"]["success"] is True
    assert vb_body["vision"]["piece_count"] == 26

    # 4. Kiểm thử chức năng 2: So sánh Ảnh 1 -> Ảnh 2 (Nước hợp lệ Qd3 & Nước sai luật Tốt đi lùi)
    p_before = DEMOS_DIR / "demo_before.jpg"
    p_legal = DEMOS_DIR / "demo_after_legal.jpg"
    p_illegal = DEMOS_DIR / "demo_after_illegal.jpg"
    if p_before.exists() and p_legal.exists() and p_illegal.exists():
        with p_before.open("rb") as f1, p_legal.open("rb") as f2:
            r_ok = client.post(
                "/api/compare-images",
                files={"image_before": ("before.jpg", f1, "image/jpeg"), "image_after": ("legal.jpg", f2, "image/jpeg")},
                data={"turn": "w"},
            ).json()
        assert r_ok["move_analysis"]["valid"] is True
        assert r_ok["move_analysis"]["move_san"] == "Qd3"

        with p_before.open("rb") as f1, p_illegal.open("rb") as f2:
            r_bad = client.post(
                "/api/compare-images",
                files={"image_before": ("before.jpg", f1, "image/jpeg"), "image_after": ("illegal.jpg", f2, "image/jpeg")},
                data={"turn": "w"},
            ).json()
        assert r_bad["move_analysis"]["valid"] is False
        assert r_bad["move_analysis"]["status_code"] == "ILLEGAL"

    # 5. Kiểm thử API Bước 2: Xét luật trực tiếp từ 2 bàn cờ 2D (/api/validate-move-2d)
    start_2d = {
        "a1": "R", "b1": "N", "c1": "B", "d1": "Q", "e1": "K", "f1": "B", "g1": "N", "h1": "R",
        "a2": "P", "b2": "P", "c2": "P", "d2": "P", "e2": "P", "f2": "P", "g2": "P", "h2": "P",
        "a7": "p", "b7": "p", "c7": "p", "d7": "p", "e7": "p", "f7": "p", "g7": "p", "h7": "p",
        "a8": "r", "b8": "n", "c8": "b", "d8": "q", "e8": "k", "f8": "b", "g8": "n", "h8": "r",
    }
    after_e4 = dict(start_2d)
    del after_e4["e2"]
    after_e4["e4"] = "P"
    r_2d_ok = client.post(
        "/api/validate-move-2d",
        json={"before_map": start_2d, "after_map": after_e4, "turn": "auto"},
    )
    assert r_2d_ok.status_code == 200
    d_ok = r_2d_ok.json()["move_analysis"]
    assert d_ok["valid"] is True
    assert d_ok["move_san"] == "e4"

    after_illegal_knight = dict(start_2d)
    del after_illegal_knight["b1"]
    after_illegal_knight["b3"] = "N"  # Mã đi thẳng 2 ô (sai luật)
    r_2d_bad = client.post(
        "/api/validate-move-2d",
        json={"before_map": start_2d, "after_map": after_illegal_knight, "turn": "auto"},
    )
    assert r_2d_bad.status_code == 200
    d_bad = r_2d_bad.json()["move_analysis"]
    assert d_bad["valid"] is False
    assert d_bad["status_code"] == "ILLEGAL"

    # 6. Kiểm thử endpoint Camera IP (/api/ipcam/snapshot) từ chối scheme không an toàn
    r_ip_bad = client.get("/api/ipcam/snapshot", params={"url": "file:///etc/passwd"})
    assert r_ip_bad.status_code == 400
