# Đề 2 — Hệ thống Nhận diện Bàn cờ, Quân cờ & Kiểm tra Tính hợp lệ Nước đi Cờ vua

Hệ thống môn **Xử lý ảnh (XLA)** tập trung vào **3 chức năng cốt lõi**:
1. **Nhận diện 4 góc bàn cờ & Nắn phẳng lưới 8×8:** Model chuyên dụng **`YOLO-Pose 4 góc`** (`chess_board_pose_4corners.pt`) + vi chỉnh 8-DOF ±0.28 ô (kèm 3 chế độ chọn: `Kết hợp AI + XLA` / `Chỉ Model AI` / `Chỉ XLA thuần` và kéo chỉnh tay 4 góc có kính lúp 2.5×).
2. **Nhận diện 12 loại quân cờ (`a1`–`h8`):** Tiền xử lý XLA chọn lọc (`Bilateral` + `CLAHE kênh L`) + **Ensemble 2 tầng `YOLO26s`** (`s4k` + `s3k_topdown`) + Horizontal-Flip TTA + cổng lọc 3D LAB + giải nhập nhằng FIDE.
3. **Kiểm tra nước đi hợp lệ liên hoàn (`Ảnh 1 → 2 → 3 → 4...`):** Chuẩn hóa 2 bàn cờ 2D song song + Luật cờ vua quốc tế FIDE + căn chỉnh ORB/RANSAC & `cv2.absdiff` lọc nhiễu + hỗ trợ **Webcam / iPhone / Camera IP**.

## Chạy nhanh
```bash
pip install -r requirements.txt
python run.py
```
Mở trình duyệt tại **`http://127.0.0.1:8000`**.

## Tài liệu chi tiết
- Hướng dẫn cài đặt, sử dụng Web, kết nối iPhone/Camera IP & xử lý lỗi: [`docs/HUONG_DAN_SU_DUNG.md`](docs/HUONG_DAN_SU_DUNG.md)
- Liên kết chi tiết thuật toán với Giáo trình XLA: [`docs/UNG_DUNG_KIEN_THUC_XLA.md`](docs/UNG_DUNG_KIEN_THUC_XLA.md)

## Kiểm thử & Độ chính xác
```bash
python -m pytest -v tests/          # 10/10 PASSED
python tests/benchmark_lighting.py  # Trung bình 6 điều kiện ánh sáng: 99.70%
```
