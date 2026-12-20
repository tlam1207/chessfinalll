"""FastAPI backend tối giản & chuẩn xác cho Hệ thống:
1. Nhận diện bàn cờ (Tự động YOLO-Seg + XLA Hough Deskew/Parity 64 ô & Chỉnh tay 4 góc chính xác)
2. Nhận diện quân cờ (Ensemble YOLO26s 4k + 3k, Flip-TTA, LAB 3D Gate, FIDE Disambiguation)
3. Kiểm tra tính hợp lệ của nước đi giữa 2 ảnh (Luật FIDE + cv2.absdiff lọc nhiễu)
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageOps
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from .chess_rules import infer_and_validate_move_between_maps
from .preprocessing import PreprocessConfig
from .vision_pipeline import ChessVisionPipeline, compute_square_diff_map

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLES_DIR = PROJECT_ROOT / "sample_images"
STATIC_DIR = PROJECT_ROOT / "static"

PRIMARY_BOARD_POSE_MODEL = MODELS_DIR / "chess_board_pose_4corners.pt"
FALLBACK_BOARD_SEG_MODEL = MODELS_DIR / "chess_board_seg.pt"
BOARD_MODEL_PATH = PRIMARY_BOARD_POSE_MODEL if PRIMARY_BOARD_POSE_MODEL.exists() else FALLBACK_BOARD_SEG_MODEL
BOARD_MODEL_NAMES = {PRIMARY_BOARD_POSE_MODEL.name, FALLBACK_BOARD_SEG_MODEL.name}
PRIMARY_PIECE_MODEL = "chess_pieces_s4k.pt"
AUX_PIECE_MODEL = "chess_pieces_s3k_topdown.pt"
ENSEMBLE_MODEL_KEY = "ensemble:s4k+s3k"

app = FastAPI(
    title="Nhận diện Bàn cờ, Quân cờ & Kiểm tra Nước đi Cờ vua",
    version="3.0.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_PIPELINES: dict[str, ChessVisionPipeline] = {}


def list_piece_model_files() -> list[Path]:
    priority = {PRIMARY_PIECE_MODEL: 0, AUX_PIECE_MODEL: 1, "chess_pieces.pt": 2}
    files = [p for p in sorted(MODELS_DIR.glob("*.pt")) if p.name not in BOARD_MODEL_NAMES]
    files.sort(key=lambda p: (priority.get(p.name, 9), p.name))
    return files


def _has_ensemble_models() -> bool:
    return (MODELS_DIR / PRIMARY_PIECE_MODEL).exists() and (MODELS_DIR / AUX_PIECE_MODEL).exists()


def get_pipeline(piece_model_name: str | None = None) -> ChessVisionPipeline:
    available = list_piece_model_files()
    if not available:
        raise HTTPException(status_code=500, detail="Không tìm thấy model quân cờ (.pt) trong models/.")

    requested = piece_model_name or (ENSEMBLE_MODEL_KEY if _has_ensemble_models() else available[0].name)

    if requested == ENSEMBLE_MODEL_KEY and _has_ensemble_models():
        if ENSEMBLE_MODEL_KEY not in _PIPELINES:
            _PIPELINES[ENSEMBLE_MODEL_KEY] = ChessVisionPipeline(
                BOARD_MODEL_PATH,
                MODELS_DIR / PRIMARY_PIECE_MODEL,
                aux_piece_model_path=MODELS_DIR / AUX_PIECE_MODEL,
                fallback_board_model_path=FALLBACK_BOARD_SEG_MODEL,
            )
        return _PIPELINES[ENSEMBLE_MODEL_KEY]

    target = MODELS_DIR / Path(requested).name
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy model quân cờ: {requested}")

    if target.name not in _PIPELINES:
        _PIPELINES[target.name] = ChessVisionPipeline(
            BOARD_MODEL_PATH, target, fallback_board_model_path=FALLBACK_BOARD_SEG_MODEL
        )
    return _PIPELINES[target.name]


def _encode_jpg_b64(img_bgr: np.ndarray | None, quality: int = 88) -> str | None:
    if img_bgr is None:
        return None
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _decode_bytes_with_exif(raw: bytes) -> np.ndarray | None:
    """Giải mã ảnh kèm tự xoay đúng chiều EXIF (tránh lỗi ảnh điện thoại bị xoay 90/180 độ)."""
    try:
        pil_img = Image.open(io.BytesIO(raw))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        rgb = np.asarray(pil_img, dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)


async def _decode_upload(image: UploadFile | None, sample_name: str | None = None) -> np.ndarray:
    img_bgr: np.ndarray | None = None
    if image is not None:
        img_bgr = _decode_bytes_with_exif(await image.read())
    elif sample_name:
        sample_path = SAMPLES_DIR / Path(sample_name).name
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail=f"Không tìm thấy ảnh mẫu: {sample_name}")
        img_bgr = _decode_bytes_with_exif(sample_path.read_bytes())
    else:
        raise HTTPException(status_code=400, detail="Vui lòng tải ảnh lên.")

    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Không thể giải mã ảnh đầu vào (file hỏng hoặc sai định dạng).")
    return img_bgr


def _parse_manual_corners(manual_corners_json: str | None) -> list[list[float]] | None:
    if not manual_corners_json or not manual_corners_json.strip():
        return None
    try:
        parsed = json.loads(manual_corners_json)
        if not isinstance(parsed, list) or len(parsed) != 4:
            raise ValueError("Cần đúng 4 điểm góc [x, y].")
        return [[float(pt[0]), float(pt[1])] for pt in parsed]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Định dạng manual_corners không hợp lệ: {exc}") from exc


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/info")
def system_info() -> dict[str, Any]:
    pipe = get_pipeline()
    return {
        "board_model": {
            "name": pipe.board_model_path.name,
            "task": getattr(pipe.board_model, "task", "segment"),
        },
        "piece_model": {
            "name": ENSEMBLE_MODEL_KEY if pipe.aux_piece_model is not None else pipe.piece_model_path.name,
            "task": getattr(pipe.piece_model, "task", "detect"),
            "num_classes": len(getattr(pipe.piece_model, "names", {})),
            "ensemble": pipe.aux_piece_model is not None,
        },
    }


@app.post("/api/analyze")
async def analyze_single_image(
    image: UploadFile | None = File(None),
    sample_name: str | None = Form(None),
    piece_model: str | None = Form(None),
    board_method: str = Form("hybrid"),
    board_conf: float = Form(0.35),
    piece_conf: float = Form(0.30),
    manual_corners: str | None = Form(None),
) -> dict[str, Any]:
    """Chức năng 1: Nhận diện bàn cờ (Hybrid / Chỉ Model / Chỉ XLA / Chỉnh tay 4 góc) và nhận diện quân cờ."""
    if board_method not in ("hybrid", "model_only", "xla_only"):
        board_method = "hybrid"
    img_bgr = await _decode_upload(image, sample_name)
    corners_pts = _parse_manual_corners(manual_corners)
    pipe = get_pipeline(piece_model)
    res = pipe.analyze(
        img_bgr,
        board_conf=board_conf,
        piece_conf=piece_conf,
        board_method=board_method,
        preprocess_cfg=PreprocessConfig(),
        manual_corners=corners_pts,
    )
    return {
        "vision": res.to_metadata(),
        "images": {
            "original": _encode_jpg_b64(img_bgr),
            "annotated": _encode_jpg_b64(res.annotated_bgr),
            "warped_grid": _encode_jpg_b64(res.warped_grid_bgr),
        },
    }


@app.post("/api/compare-images")
async def compare_two_images(
    image_before: UploadFile = File(...),
    image_after: UploadFile = File(...),
    piece_model: str | None = Form(None),
    board_method: str = Form("hybrid"),
    turn: str = Form("auto"),
    board_conf: float = Form(0.35),
    piece_conf: float = Form(0.30),
    manual_corners_before: str | None = Form(None),
    manual_corners_after: str | None = Form(None),
) -> dict[str, Any]:
    """Chức năng 2 (tích hợp trọn vẹn chức năng 1 cho cả 2 ảnh):
    Nhận diện bàn cờ (Hybrid / Chỉ Model / Chỉ XLA / Chỉnh tay 4 góc riêng từng ảnh),
    đăng ký ảnh ORB+RANSAC + trừ ảnh LAB để lọc nhiễu ô đứng yên, và kiểm tra tính hợp lệ nước đi.
    """
    if board_method not in ("hybrid", "model_only", "xla_only"):
        board_method = "hybrid"
    if turn not in ("auto", "w", "b"):
        turn = "auto"
    img1 = await _decode_upload(image_before)
    img2 = await _decode_upload(image_after)
    corners1 = _parse_manual_corners(manual_corners_before)
    corners2 = _parse_manual_corners(manual_corners_after)
    pipe = get_pipeline(piece_model)
    pre_cfg = PreprocessConfig()

    res1 = pipe.analyze(
        img1,
        board_conf=board_conf,
        piece_conf=piece_conf,
        board_method=board_method,
        preprocess_cfg=pre_cfg,
        manual_corners=corners1,
    )
    locked_orient = res1.orientation_used if res1.success else "auto"
    res2 = pipe.analyze(
        img2,
        board_conf=board_conf,
        piece_conf=piece_conf,
        board_method=board_method,
        orientation=locked_orient,
        preprocess_cfg=pre_cfg,
        manual_corners=corners2,
    )

    move_analysis = None
    pixel_diff_scores: dict[str, float] | None = None
    if res1.success and res2.success:
        if res1.warped_bgr is not None and res2.warped_bgr is not None:
            pixel_diff_scores, _ = compute_square_diff_map(
                res1.warped_bgr,
                tuple(res1.grid_bounds),
                res2.warped_bgr,
                tuple(res2.grid_bounds),
                res1.orientation_used,
                orig_before=img1,
                orig_after=img2,
                homography_total_before=res1.homography_total,
            )
        move_analysis = infer_and_validate_move_between_maps(
            res1.piece_map,
            res2.piece_map,
            turn=turn,
            square_confidences=res2.square_confidences,
            pixel_diff_scores=pixel_diff_scores,
        ).to_dict()

    return {
        "before": {
            "vision": res1.to_metadata(),
            "original": _encode_jpg_b64(img1),
            "annotated": _encode_jpg_b64(res1.annotated_bgr),
            "warped_grid": _encode_jpg_b64(res1.warped_grid_bgr),
        },
        "after": {
            "vision": res2.to_metadata(),
            "original": _encode_jpg_b64(img2),
            "annotated": _encode_jpg_b64(res2.annotated_bgr),
            "warped_grid": _encode_jpg_b64(res2.warped_grid_bgr),
        },
        "pixel_diff_scores": pixel_diff_scores if (res1.success and res2.success) else None,
        "move_analysis": move_analysis,
    }


@app.post("/api/validate-move-2d")
def validate_move_from_2d(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Bước 2 của Chức năng 2: Xét luật cờ vua trực tiếp dựa trên 2 bàn cờ 2D đã chuẩn hóa
    (before_map -> after_map), có thể đã được người dùng kiểm tra/sửa tay trước khi chấm luật.
    """
    before_map = payload.get("before_map")
    after_map = payload.get("after_map")
    if not isinstance(before_map, dict) or not isinstance(after_map, dict):
        raise HTTPException(status_code=400, detail="Cần cung cấp đủ before_map và after_map hợp lệ.")

    turn = payload.get("turn", "auto")
    if turn not in ("auto", "w", "b"):
        turn = "auto"

    # Khi người dùng đã kiểm tra/sửa 2 bàn 2D trực tiếp, xét luật chuẩn xác 100% theo đúng 2 bàn 2D đó
    use_absdiff = bool(payload.get("use_absdiff", False))
    pixel_diff = payload.get("pixel_diff_scores") if use_absdiff else None

    analysis = infer_and_validate_move_between_maps(
        before_map,
        after_map,
        turn=turn,
        pixel_diff_scores=pixel_diff if isinstance(pixel_diff, dict) else None,
    )
    return {"move_analysis": analysis.to_dict()}


def _grab_frame_from_ip_camera(url: str) -> bytes:
    """Lấy 1 khung hình JPEG trực tiếp từ Camera IP / Điện thoại (HTTP snapshot, MJPEG hoặc RTSP)."""
    clean_url = (url or "").strip()
    parsed = urlparse(clean_url)
    if parsed.scheme not in ("http", "https", "rtsp") or not parsed.netloc:
        raise HTTPException(
            status_code=400,
            detail="URL Camera IP không hợp lệ. Chỉ hỗ trợ đường dẫn bắt đầu bằng http://, https:// hoặc rtsp://.",
        )

    # 1. Đường siêu nhanh cho HTTP snapshot ảnh tĩnh (vd: http://192.168.1.x:8080/shot.jpg, /photo.jpg, /capture)
    lower_path = parsed.path.lower()
    if parsed.scheme in ("http", "https") and not any(k in lower_path for k in ("/video", ".mjpg", ".mjpeg", "stream")):
        try:
            req = urllib.request.Request(clean_url, headers={"User-Agent": "ChessVision/1.0"})
            with urllib.request.urlopen(req, timeout=3.5) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "image/" in ctype:
                    raw = resp.read(8 * 1024 * 1024)
                    img = _decode_bytes_with_exif(raw)
                    if img is not None:
                        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                        if ok:
                            return buf.tobytes()
        except Exception:
            # Nếu không phải ảnh tĩnh (vd là luồng MJPEG /video), tự chuyển xuống OpenCV VideoCapture
            pass

    # 2. Luồng MJPEG HTTP hoặc RTSP qua OpenCV VideoCapture (có timeout tránh treo server)
    cap = cv2.VideoCapture()
    try:
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.open(clean_url):
            raise HTTPException(
                status_code=502,
                detail="Không kết nối được tới Camera IP. Hãy kiểm tra lại URL, tài khoản/mật khẩu RTSP và đảm bảo chung mạng Wi-Fi.",
            )
        frame = None
        for _ in range(2):
            ok_read, f = cap.read()
            if ok_read and f is not None and f.size > 0:
                frame = f
        if frame is None:
            raise HTTPException(status_code=502, detail="Camera IP đã mở nhưng không đọc được khung hình.")
        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok_enc:
            raise HTTPException(status_code=500, detail="Không thể nén ảnh JPEG từ Camera IP.")
        return buf.tobytes()
    finally:
        cap.release()


@app.get("/api/ipcam/snapshot")
def get_ipcam_snapshot(url: str = Query(..., description="URL Camera IP (http://... hoặc rtsp://...)")) -> Response:
    """Lấy 1 khung hình JPEG mới nhất từ Camera IP để hiển thị preview trên web và chụp phân tích."""
    jpg_bytes = _grab_frame_from_ip_camera(url)
    return Response(
        content=jpg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )
