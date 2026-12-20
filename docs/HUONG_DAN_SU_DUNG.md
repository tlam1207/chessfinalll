# HƯỚNG DẪN SỬ DỤNG CHI TIẾT HỆ THỐNG
## Đề 2: Nhận diện Bàn cờ, Quân cờ và Kiểm tra Tính hợp lệ của Nước đi Cờ vua

---

## 1. Giới thiệu tổng quan

Hệ thống phục vụ môn **Xử lý ảnh (XLA)**, kết hợp **Deep Learning (YOLO-Pose + Ensemble YOLO26s)** và **các kỹ thuật Xử lý ảnh kinh điển**, tập trung gọn gàng, dễ dùng vào **3 chức năng cốt lõi**:

1. **Nhận diện 4 góc bàn cờ & Nắn phẳng lưới 8×8 (3 chế độ tùy chọn + Chỉnh tay 4 góc):**
   - **Kết hợp Model AI + XLA (`hybrid` — Mặc định, khuyên dùng):**
     - Dùng mô hình chuyên dụng **`YOLO-Pose 4 góc`** (`chess_board_pose_4corners.pt`) dự đoán trực tiếp **4 tọa độ góc vùng 64 ô cờ `[TL, TR, BR, BL]`**, bỏ qua viền gỗ dày, viền chữ số `a–h, 1–8` và bảng phím ngoài.
     - Kết hợp **vi chỉnh 8 bậc tự do (`micro8dof`, giới hạn chặt ±0.28 ô)** tối ưu theo **tín hiệu biên đổi dấu**, **độ phân tán `IQR` trong lòng ô** và **định lý bước nhảy 2 chiều**; tự đối chiếu chéo với `chess_board_seg.pt` dự phòng nếu gặp ảnh quá tối hoặc bàn gập rãnh đậm.
     - Biến đổi phối cảnh **Homography $3\times 3$ (`INTER_CUBIC`)** (Chương 8) đưa về bàn cờ phẳng chuẩn `800×800` có 64 ô bằng nhau.
   - **Chỉ dùng Model AI (`model_only`):** Dùng thẳng 4 điểm góc từ **`YOLO-Pose 4 góc`** đưa trực tiếp vào Homography $3\times 3$.
   - **Chỉ dùng Xử lý ảnh thuần (`xla_only`):** Không gọi mô hình YOLO bàn cờ; phát hiện hoàn toàn bằng **ChESS X-Corner** + **Canny/Adaptive Threshold** + **Hình thái học** + **Contour/Hough** + **Kiểm định caro 64 ô**.
   - **Chỉnh nắn 4 góc bằng tay:** Kéo trực tiếp 4 chấm `TL, TR, BR, BL` kèm **kính lúp phóng đại 2.5×** (áp dụng cho cả Tab 1 lẫn từng Ảnh ở Tab 2).

2. **Nhận diện 12 loại quân cờ & Số hóa tọa độ (`a1`–`h8`):**
   - **Tiền xử lý chọn lọc:** Lọc giữ biên **Bilateral** (Chương 3) + Khử ám màu mềm & **CLAHE chỉ trên kênh L** trong không gian `LAB` (Chương 2 & 5).
   - **Ensemble 2 tầng `YOLO26s`:** `chess_pieces_s4k.pt` (4.072 ảnh đa bộ cờ) + `chess_pieces_s3k_topdown.pt` (3.137 ảnh góc thẳng/lóa đèn), tăng cường bằng **Horizontal-Flip TTA**, **cổng lọc 3D LAB** (chặn logo in phẳng), **tự tính điểm chân đế `y-anchor` theo góc phối cảnh** và **giải nhập nhằng Vua/Hậu chuẩn FIDE**.
   - Xuất bàn cờ 2D **đồng bộ cùng hướng ảnh chụp**, cho phép bấm sửa tay từng ô và sao chép chuỗi **FEN**.

3. **Kiểm tra tính hợp lệ của nước đi liên hoàn (`Ảnh 1 → 2 → 3 → 4...`):**
   - Chuẩn hóa ngầm Ảnh trước và Ảnh sau thành **2 bàn cờ 2D song song** (hiển thị cả 2 bàn 2D + mũi tên xanh/đỏ + cho phép sửa tay từng ô và chỉnh 4 góc riêng cho từng ảnh).
   - Chấm luật cờ vua quốc tế **FIDE** đầy đủ (6 loại quân, nhập thành, bắt tốt qua đường, phong cấp, chiếu/tự mở chiếu, giải thích chi tiết lỗi vi phạm bằng tiếng Việt) kết hợp căn chỉnh **ORB + RANSAC** & **phép trừ ảnh `cv2.absdiff`** lọc nhiễu các ô đứng yên.
   - Hỗ trợ **Cập nhật bàn cờ liên hoàn**: bấm **`⏭️ Cập nhật bàn cờ`** để đẩy Ảnh 2 làm Ảnh trước mới (giữ nguyên cả 4 góc tay lẫn bàn 2D đã sửa) và kiểm tra tiếp Ảnh 3, Ảnh 4...
   - **Tích hợp đầy đủ Camera:** hỗ trợ **Webcam máy tính**, **iPhone (Continuity Camera / Iriun)** và **Camera IP (`http://`, `rtsp://`)** ở cả Tab 1 (chụp 1 lần + Quét trực tiếp Live) và Tab 2.

---

## 2. Cấu trúc thư mục dự án

```text
Chess_System_De2_FULL/
├── run.py                             # File khởi chạy server web (FastAPI + Uvicorn)
├── requirements.txt                   # Danh sách thư viện Python cần cài đặt
├── README.md                          # Tóm tắt nhanh dự án
├── models/                            # Các trọng số AI đã huấn luyện (.pt)
│   ├── chess_board_pose_4corners.pt   # Model 1 chính: Nhận diện trực tiếp 4 góc bàn cờ (YOLO-Pose 4 keypoints)
│   ├── chess_board_seg.pt             # Model 1 dự phòng đối chiếu chéo (YOLO26n-Seg)
│   ├── chess_pieces_s4k.pt            # Model 2 chính: Nhận diện 12 quân cờ (YOLO26s, 4.072 ảnh)
│   ├── chess_pieces_s3k_topdown.pt    # Model 2 phụ trợ Ensemble: Góc thẳng 90° & lóa đèn (YOLO26s, 3.137 ảnh)
│   └── chess_pieces.pt                # Model 2 siêu nhẹ dự phòng (YOLO26n)
├── src/                               # Mã nguồn lõi Backend & Xử lý ảnh
│   ├── preprocessing.py               # Tiền xử lý: Bilateral, Khử ám màu LAB, CLAHE, đánh giá ánh sáng
│   ├── board_corners.py               # Hình học 4 góc: Fit 4 cạnh, Padded-Warp, Alternating-Gradient, IQR, 8-DOF, ChESS X-Corner
│   ├── vision_pipeline.py             # Pipeline thị giác hoàn chỉnh + Ensemble 2 tầng + ORB/RANSAC absdiff
│   ├── chess_rules.py                 # Bộ luật FIDE, kiểm định FEN, suy luận nước đi + giải thích tiếng Việt
│   ├── error_handler.py               # Chuẩn hóa báo cáo lỗi / cảnh báo / gợi ý khắc phục
│   └── app.py                         # FastAPI REST API (/api/analyze, /api/compare-images, /api/validate-move-2d, /api/ipcam/snapshot)
├── static/                            # Giao diện Web tối giản 2 Tab
│   ├── index.html                     # Bố cục 2 Tab: Nhận diện bàn cờ & Kiểm tra nước đi + Webcam / Camera IP
│   ├── styles.css                     # Giao diện nền tối hiện đại, bàn cờ ô chuẩn bằng nhau
│   └── app.js                         # Xử lý upload, Webcam/IP Cam, kéo chỉnh 4 góc có kính lúp, cập nhật nước đi liên hoàn
├── tests/                             # Bộ kiểm thử tự động & đo hiệu năng ánh sáng
│   ├── test_chess_rules.py            # Kiểm thử bộ luật FIDE, FEN và lọc nhiễu absdiff
│   ├── test_vision_and_api.py         # Kiểm thử pipeline thị giác, 3 chế độ bàn cờ, 2D API, IP Cam API
│   └── benchmark_lighting.py          # Đo độ chính xác trên 6 điều kiện ánh sáng & nhiễu
├── sample_images/                     # 7 ảnh mẫu đa trạng thái (1 → 32 quân, Xanh–Trắng & Vàng–Bạc) + cặp demo hợp lệ/sai luật
├── test_15_new_images/                # 15 ảnh bàn cờ thực tế đa chất liệu (gỗ, nhựa, kim loại, điện tử, ngoài trời)
├── outputs/
│   └── lighting_benchmark.json        # Báo cáo đo kiểm 6 điều kiện ánh sáng mới nhất (TB 99.70%)
└── docs/
    ├── HUONG_DAN_SU_DUNG.md           # Tài liệu hướng dẫn sử dụng chi tiết này
    └── UNG_DUNG_KIEN_THUC_XLA.md      # Liên kết chi tiết thuật toán với Giáo trình XLA
```

---

## 3. Yêu cầu hệ thống & Cài đặt

### 3.1. Yêu cầu phần cứng & phần mềm
- **Hệ điều hành:** macOS, Windows hoặc Linux.
- **Python:** Phiên bản `3.10` trở lên (khuyến nghị dùng môi trường ảo `.venv`).
- **RAM:** Tối thiểu `4 GB` (khuyến nghị `8 GB`). Chạy mượt trên **CPU**, không bắt buộc GPU rời.

### 3.2. Cài đặt thư viện (khi chạy trên máy mới)
Mở Terminal (macOS/Linux) hoặc PowerShell/CMD (Windows) tại thư mục dự án:

```bash
# 1. Tạo và kích hoạt môi trường ảo (macOS / Linux)
python3 -m venv .venv
source .venv/bin/activate

# (Trên Windows PowerShell, dùng 2 lệnh sau thay thế):
# python -m venv .venv
# .venv\Scripts\Activate.ps1

# 2. Cài đặt toàn bộ thư viện
pip install -r requirements.txt
```

---

## 4. Khởi chạy hệ thống

### 4.1. Chạy server Web
- **Trên máy hiện tại (đã cài sẵn `.venv`):**
  ```bash
  cd /Users/macbook/.gemini/antigravity/scratch/Chess_System_De2_FULL && /Users/macbook/.gemini/antigravity/scratch/chess-vision-validator/.venv/bin/python run.py
  ```
- **Trên máy mới (đã kích hoạt `.venv` ở bước 3.2):**
  ```bash
  python run.py
  ```

### 4.2. Truy cập giao diện Web
- Khi Terminal hiện: `Uvicorn running on http://127.0.0.1:8000`
- Mở **Google Chrome** hoặc **Safari** và truy cập: **`http://127.0.0.1:8000`**
- Dừng server: bấm **`Ctrl + C`** trong Terminal.
- Làm mới cache trình duyệt khi cần: **`Cmd + Shift + R`** (macOS) hoặc **`Ctrl + Shift + R`** (Windows).

---

## 5. Hướng dẫn sử dụng từng chức năng trên Web

Giao diện gồm **2 Tab chính** ở góc trên bên phải:

### 5.1. Tab `1. Nhận diện bàn cờ`

1. **Chọn nguồn ảnh đầu vào (2 cách):**
   - **Tải file ảnh:** Nhấp hoặc kéo thả ảnh `.jpg / .png / .webp` vào ô tải ảnh bên trái — hệ thống **tự động phân tích ngay**.
   - **Dùng Camera:** Bấm **`🎥 Mở Webcam`** → chọn:
     - **`💻 Webcam / iPhone`:** Chọn webcam máy tính, iPhone (*Continuity Camera*) hoặc *Iriun Webcam* (bấm **`🔄`** để làm mới danh sách camera).
     - **`🌐 Camera IP (URL)`:** Dán link `http://192.168.x.x:8080/shot.jpg` hoặc `rtsp://user:pass@...` → bấm **`🔌 Kết nối`**.
     - Bấm **`📸 Chụp & Phân tích`** để chụp 1 ảnh nét, hoặc bấm **`🔴 Quét trực tiếp (Live)`** để cập nhật bàn cờ tự động liên tục (~1.5 giây/khung).
2. **Chọn phương pháp nhận diện bàn cờ & độ tin cậy:**
   - **Phương pháp:** `🤝 Kết hợp Model AI + Xử lý ảnh` (mặc định, chính xác nhất), `🤖 Chỉ dùng Model đã train (YOLO-Pose 4 góc)` hoặc `📐 Chỉ dùng Xử lý ảnh thuần`.
   - **Độ tin cậy bàn cờ** (mặc định `0.35`) & **Độ tin cậy quân cờ** (mặc định `0.30`): kéo chỉnh khi gặp ảnh tối/mờ rồi bấm **`🔍 Phân tích bàn cờ`**.
3. **Chỉnh nắn 4 góc bằng tay (khi gặp góc chụp cực khó):**
   - Bấm **`✏️ Chỉnh nắn 4 góc bằng tay`** → kéo 4 chấm màu `TL, TR, BR, BL` sát 4 góc vùng 64 ô cờ (tự hiện **kính lúp phóng đại 2.5×**) → bấm **`✅ Áp dụng & Nắn lại`**.
   - Bấm **`🤖 Khôi phục 4 góc tự động`** để quay lại chế độ tự động.
4. **Đọc kết quả & Sửa tay nhanh:**
   - Xem **Ảnh gốc & 4 góc**, **Lưới 8×8 đã nắn phẳng** và **Bàn cờ 2D số hóa** (xoay cùng hướng ảnh chụp; có nút **`🔄 Xoay góc nhìn`**).
   - Bấm vào bất kỳ ô nào trên bàn cờ 2D (nhất là ô viền vàng độ tin cậy thấp hoặc viền đỏ dấu `?`) → chọn lại loại quân → bấm **`Lưu ô`**.
   - Bấm **`📋 Copy FEN`** để sao chép chuỗi FEN thế cờ.

---

### 5.2. Tab `2. Kiểm tra nước đi` (Hỗ trợ cập nhật liên hoàn `Ảnh 1 → 2 → 3 → 4...`)

1. **Chọn cấu hình ở góc trên bên phải:**
   - Phương pháp nhận diện bàn cờ (`Kết hợp AI + XLA` / `Chỉ Model AI` / `Chỉ XLA thuần`).
   - Lượt đi: `🔄 Tự động nhận diện lượt đi` (mặc định), `⚪ Trắng đi` hoặc `⚫ Đen đi`.
2. **Đưa 2 ảnh vào (Upload từ máy hoặc Chụp trực tiếp bằng Webcam / Camera IP):**
   - **Upload ảnh:** Kéo thả hoặc bấm chọn **Ảnh 1 — Trước nước đi** và **Ảnh 2 — Sau nước đi**, rồi bấm **`⚖️ Kiểm tra nước đi`**.
   - **Dùng Camera:** Bấm **`🎥 Mở Webcam`** → bấm **`1️⃣ Chụp Ảnh trước`** → đi 1 nước cờ thật → bấm **`2️⃣ Chụp Ảnh sau & Kiểm tra`** (tự động chấm luật ngay!).
3. **Xem kết quả & Sửa tay nếu cần:**
   - **✅ NƯỚC ĐI HỢP LỆ:** Hiển thị ký hiệu chuẩn quốc tế (VD: `[e4]`, `[Qd3]`, `[O-O]`), giải thích loại nước đi và vẽ **mũi tên xanh lá** trên bàn cờ 2D sau nước đi.
   - **🚨 NƯỚC ĐI KHÔNG HỢP LỆ:** Báo rõ lý do vi phạm luật FIDE bằng tiếng Việt (sai lượt, ăn quân cùng màu, đi xuyên quân cản, Tốt đi lùi, Mã đi sai chữ L, tự mở chiếu...) và vẽ **mũi tên đỏ**.
   - Hiển thị **song song 2 bàn cờ 2D** của Ảnh trước và Ảnh sau, kèm nút **`✏️ 4 góc Ảnh 1` / `✏️ 4 góc Ảnh 2`** và cho phép bấm sửa từng ô trực tiếp trên bàn 2D (tự chấm luật lại ngay sau khi bấm `Lưu ô`).
4. **Cập nhật bàn cờ để kiểm tra liên tiếp Ảnh 3, Ảnh 4...:**
   - Sau khi kiểm tra xong **Ảnh 1 → Ảnh 2**, bấm **`⏭️ Cập nhật bàn cờ → Check Ảnh 3`**:
     - **Ảnh 2** (kèm toàn bộ 4 góc chỉnh tay & ô đã sửa tay trên bàn 2D nếu có) tự động trở thành **Ảnh trước mới**.
     - Khung bên phải sẵn sàng nhận **Ảnh 3** (tiếp tục **Ảnh 3 → 4**, **4 → 5**...), tự lưu chuỗi lịch sử nước đi mini (`1. e4 → 2. e5 → ...`) và tự đảo lượt nếu bạn đang chọn cố định Trắng/Đen.
   - Bấm **`🔄 Bắt đầu lại từ Ảnh 1`** để bắt đầu ván mới.

---

## 6. Kết nối Camera iPhone / Điện thoại với MacBook

### Cách 1: Dùng iPhone làm Webcam cho Mac (*Continuity Camera — Không cần cài app*)
1. Mac và iPhone dùng chung **Apple ID**, cùng bật **Wi-Fi + Bluetooth**.
2. Trên iPhone: **Cài đặt → Cài đặt chung → AirPlay & Thông suốt → bật `Camera thông suốt`**.
3. **Cắm cáp USB** nối iPhone với Mac (bấm *Tin cậy* nếu hỏi) hoặc **khóa tắt màn hình iPhone** đặt nằm ngang gần Mac.
4. Mở **`http://127.0.0.1:8000`** bằng **Google Chrome hoặc Safari** → bấm **`🎥 Mở Webcam`** → bấm **`🔄`** → chọn **`iPhone ... Camera`** *(tránh chọn `Desk View Camera`)*.

### Cách 2: Dùng app Iriun Webcam *(cho iPhone khác Apple ID hoặc Android)*
1. Cài **Iriun Webcam** trên điện thoại và Mac (`https://iriun.com`), mở app trên cả 2 máy.
2. Trên web bấm **`🎥 Mở Webcam`** → chọn **`Iriun Webcam`**.

### Cách 3: Camera IP qua mạng Wi-Fi
- Mở tab **`🌐 Camera IP (URL)`** trong khung Webcam → dán link `http://192.168.x.x:8080/shot.jpg` hoặc `rtsp://user:pass@192.168.x.x:554/...` → bấm **`🔌 Kết nối`**.

---

## 7. Kiểm thử tự động & Đánh giá độ chính xác

### 7.1. Chạy bộ kiểm thử tự động (`pytest`)
```bash
python -m pytest -v tests/
```
Kết quả đạt chuẩn: **`10/10 PASSED`** (kiểm thử toàn bộ luật FIDE, kiểm định FEN, lọc nhiễu `absdiff`, pipeline thị giác 7 trạng thái, 3 chế độ bàn cờ, chỉnh tay 4 góc, so sánh 2 ảnh, API 2D `/api/validate-move-2d` và bảo mật `/api/ipcam/snapshot`).

### 7.2. Chạy đo độ ổn định dưới 6 điều kiện ánh sáng & nhiễu
```bash
python tests/benchmark_lighting.py
```

Kết quả đo thực tế mới nhất ([lighting_benchmark.json](file:///Users/macbook/.gemini/antigravity/scratch/chess-system-de2/outputs/lighting_benchmark.json)):

| Điều kiện ánh sáng / nhiễu | Nhận diện bàn cờ | Độ chính xác 64 ô |
| :--- | :-: | :-: |
| Bình thường (`normal`) | 7/7 (100%) | **100.00%** |
| Thiếu sáng (`dark`) | 7/7 (100%) | **100.00%** |
| Tương phản thấp (`low_contrast`) | 7/7 (100%) | **100.00%** |
| Sáng lóa (`bright_glare`) | 7/7 (100%) | **99.78%** |
| Nhiễu hạt (`gaussian_noise`) | 7/7 (100%) | **99.55%** |
| Bóng đổ gắt (`shadow_gradient`) | 7/7 (100%) | **98.88%** |
| **Trung bình 6 điều kiện** | **100%** | **99.70%** |

- Kiểm chứng trực quan thêm trên **31 ảnh thực tế ngoài tập mẫu** (gỗ, nhựa, kim loại, điện tử, ngoài trời, góc thấp): **31/31 (100%)** nhận diện thành công 4 góc bàn cờ.

---

## 8. Xử lý lỗi thường gặp (Troubleshooting)

| Vấn đề / Mã lỗi | Nguyên nhân | Cách khắc phục |
| :--- | :--- | :--- |
| Webcam hiện màn hình đen trên Mac | Mở trong webview nhúng, chưa cấp quyền Camera macOS, hoặc chọn nhầm `Desk View Camera` | Mở **`http://127.0.0.1:8000`** bằng **Chrome/Safari**, bật quyền Camera trong *System Settings → Privacy & Security → Camera*, và chọn **`iPhone Camera`** (không chọn `Desk View`). |
| `E_BOARD_NOT_FOUND` | Bàn cờ quá nhỏ, bị cắt góc hoặc tối quá | Đảm bảo đủ 4 góc trong khung, giảm độ tin cậy bàn cờ xuống `0.20`, hoặc bấm **`✏️ Chỉnh nắn 4 góc bằng tay`**. |
| `W_PIECE_LOW_CONF` / `W_MISSING_PIECE_SUSPECTED` | Quân cờ bị che khuất 1 phần hoặc bóng đổ gắt | Ô được đánh dấu **viền vàng / viền đỏ `?`** — bấm trực tiếp vào ô trên bàn 2D để sửa nhanh. |
| `E_WRONG_TURN` | Di chuyển quân sai lượt | Đổi mục lượt đi ở Tab 2 về **`🔄 Tự động nhận diện lượt đi`** hoặc chọn đúng bên đi. |
| `E_MOVE_TOO_MANY_CHANGES` | Thay đổi > 4 ô giữa 2 ảnh | Đảm bảo chỉ thực hiện đúng 1 nước đi, không có tay che bàn cờ và căn chuẩn 4 góc cả 2 ảnh. |
| Không kết nối được Camera IP (`502`) | Sai URL, sai tài khoản RTSP hoặc khác mạng Wi-Fi | Kiểm tra Mac và camera IP đang chung Wi-Fi, thử mở URL ảnh tĩnh `/shot.jpg` trước trên trình duyệt. |

---

## 9. Tham khảo nhanh REST API

| Method | Endpoint | Mô tả |
| :---: | :--- | :--- |
| `GET` | `/` | Giao diện web 2 Tab chính. |
| `GET` | `/api/info` | Thông tin Model 1 (`YOLO-Pose 4 góc`) & Model 2 (`Ensemble YOLO26s`) đang chạy. |
| `POST` | `/api/analyze` | Nhận diện bàn cờ & quân cờ từ 1 ảnh (`image`, `board_method`, `board_conf`, `piece_conf`, tùy chọn `manual_corners`). |
| `POST` | `/api/compare-images` | So sánh 2 ảnh (`image_before`, `image_after`, `board_method`, `turn`, `manual_corners_before`, `manual_corners_after`). |
| `POST` | `/api/validate-move-2d` | Xét luật FIDE trực tiếp giữa 2 bàn cờ 2D (`before_map`, `after_map`, `turn`). |
| `GET` | `/api/ipcam/snapshot` | Lấy 1 khung hình JPEG trực tiếp từ Camera IP (`url=http://...` hoặc `rtsp://...`). |
