# Chọn lọc & Ứng dụng Kiến thức Giáo trình Xử lý ảnh số (XLA) vào Dự án Cờ vua

Thay vì áp dụng dàn trải mọi phép xử lý, hệ thống **chọn lọc đúng 4 nhóm kỹ thuật XLA cốt lõi có hiệu quả thực nghiệm cao nhất** cho bài toán bàn cờ vua, tạo thành một pipeline thống nhất:

> **Ảnh đầu vào** → **(1) Tiền xử lý chọn lọc (Bilateral + CLAHE kênh L)** → **Model 1 (YOLO-Seg)** → **(2) Hình thái học làm sạch mask & rút 4 góc** → **(3) Biến đổi phối cảnh Homography $3\times 3$ (`INTER_CUBIC`)** → **(4) Tự động khóa lưới 8×8 bằng Auto-Canny + HoughLinesP** → **Model 2 (Nhận diện quân cờ trên ảnh đã tiền xử lý) + Chiếu chân đế bằng $H_{\text{total}}$**

---

## 1. Bảng 4 nhóm kỹ thuật XLA chọn lọc đã tích hợp

| Nhóm kỹ thuật | Tham chiếu Giáo trình XLA | File cài đặt | Vai trò cụ thể |
| :--- | :--- | :--- | :--- |
| **1. Tiền xử lý khử nhiễu & cân bằng sáng chọn lọc** | **Chương 3 (CT 3.6):** Lọc Bilateral<br>**Chương 2 (CT 2.16, 2.18) & Chương 5 (CT 5.5):** CLAHE chỉ trên kênh `L` của hệ màu `LAB` | [preprocessing.py](file:///Users/macbook/.gemini/antigravity/scratch/chess-system-de2/src/preprocessing.py) | Khử nhiễu hạt nhưng giữ biên sắc nét; cân bằng vùng sáng/tối và bóng đổ mà **không làm lệch màu quân cờ**. Ảnh sau tiền xử lý được dùng thống nhất cho cả Model 1 và Model 2 (thực nghiệm tăng độ tin cậy nhận diện quân cờ trên 6/7 bộ cờ thử nghiệm). |
| **2. Làm sạch mặt nạ Hình thái học & Căn chỉnh 4 góc 8-DOF (Padded-Warp)** | **Chương 6 (CT 6.4):** Phép Đóng/Mở (`MORPH_CLOSE`, `MORPH_OPEN`)<br>**Chương 7 & 8:** Fit 4 đường thẳng cạnh **RANSAC + Huber**; nắn phẳng mở rộng lề 14% (`Padded-Warp`); tín hiệu biên đổi dấu `alt_x / alt_y`; **Định lý bước nhảy 2 chiều** trên 14 đường nội bộ + **phạt phân tán IQR trong lòng ô**; vi chỉnh 4 góc độc lập **8-DOF** & ChESS X-Corner | [board_corners.py](file:///Users/macbook/.gemini/antigravity/scratch/chess-system-de2/src/board_corners.py), [vision_pipeline.py](file:///Users/macbook/.gemini/antigravity/scratch/chess-system-de2/src/vision_pipeline.py) | Chống lệch nửa ô (bị bóng cạnh quân cờ kéo lệch), chống trượt 1 hàng/cột ra viền gỗ hoặc mặt bàn trắng, tự loại bàn phím điện tử/viền dày, cứu hàng/cột bị mask cắt hụt, và chiếu ngược đúng 4 góc lưới 8×8 về ảnh gốc qua $H^{-1}$. |
| **3. Biến đổi phối cảnh & Tọa độ thuần nhất $3\times 3$** | **Chương 8 (CT 8.1, 8.3 & Mục 8.1.1, 8.3.2–8.3.3, Hình 8.3, Công thức 8.5):** Ánh xạ ngược, nội suy bậc ba `INTER_CUBIC`, ghép phép biến hình bằng nhân ma trận $H_{\text{total}} = H_{\text{grid}} \cdot H_{\text{board}}$ | [vision_pipeline.py](file:///Users/macbook/.gemini/antigravity/scratch/chess-system-de2/src/vision_pipeline.py) | Nắn phẳng bàn cờ hình thang chụp nghiêng về hình vuông chuẩn `800×800`; chiếu thẳng điểm chân đế quân cờ từ ảnh chưa biến dạng phối cảnh sang tọa độ ô 8×8 chỉ bằng 1 phép nhân ma trận $3\times 3$. |
| **4. Phát hiện biên & Tự động khóa lưới 8×8** | **Chương 7 (CT 7.3):** Auto-Canny tự chọn 2 ngưỡng từ ảnh<br>**Chương 7 (Mục 7.3.2 & CT 7.5):** Biến đổi Hough xác suất `HoughLinesP` theo tham số $(\rho, \theta)$<br>**Chương 3 (CT 3.7):** Gradient Sobel hỗ trợ | [vision_pipeline.py](file:///Users/macbook/.gemini/antigravity/scratch/chess-system-de2/src/vision_pipeline.py) | Tự động dò 7 đường lưới phân cách bên trong bàn cờ đã nắn phẳng → khóa chính xác khung lưới 8×8 thật `[x0, y0, x1, y1]`, tự bỏ viền gỗ và viền chữ số `a–h, 1–8` kể cả khi 4 cạnh viền không đều nhau. |

*(Bổ sung Chương 5 — CT 5.4: Khoảng cách màu trong không gian `LAB` được dùng làm cơ chế dự phòng phân tách 2 phe K-Means LAB khi gặp bộ cờ có màu khác chuẩn đen–trắng như Vàng đồng vs Bạc hoặc Kem vàng vs Đen).*

---

## 2. Cơ sở toán học trọng tâm & Câu hỏi vấn đáp thường gặp

1. **Vì sao không chạy Model 2 (nhận diện quân cờ) trực tiếp lên ảnh đã nắn phẳng `warpPerspective`?**
   - Thực nghiệm đo trực tiếp cho thấy trên ảnh chụp nghiêng, `warpPerspective` kéo dãn thân quân cờ 3D khiến độ chính xác giảm mạnh (mất 8–9/32 quân trên bàn nghiêng). Chạy Model 2 trên **ảnh đã tiền xử lý XLA sạch (cắt sát vùng bàn cờ)** giữ nguyên dáng 3D tự nhiên của quân, sau đó chiếu điểm chân đế qua $H_{\text{total}}$ sang lưới 8×8 cho kết quả cao nhất.
2. **Vì sao Biến đổi Hough dùng $(\rho, \theta)$ với $x\cos\theta + y\sin\theta = \rho$ thay vì $y = ax + b$? *(Chương 7 — Mục 7.3.2)***
   - Tham số $(a, b)$ chạy tới $\pm\infty$, không biểu diễn được **đường thẳng đứng** (như 9 đường dọc của bàn cờ sau khi nắn phẳng!) và chia lưới theo $a$ không đều góc. Tham số $(\rho, \theta)$ hữu hạn và biểu diễn chính xác mọi hướng kể cả đường dọc ($\theta = 0^\circ$).
3. **Vì sao phải dùng Biến đổi phối cảnh (Homography $3\times 3$) chứ không dùng Affine? *(Chương 8 — Hình 8.3 & Công thức 8.5)***
   - Phép Affine giữ hai đường song song mãi song song, không nắn được bàn cờ hình thang chụp nghiêng. Homography dùng hàng cuối $[h_{31}, h_{32}, 1]$ và chia cho $s = h_{31}x + h_{32}y + h_{33}$ để khôi phục đúng hình vuông, đồng thời ghép được $H_{\text{total}} = H_{\text{grid}} \cdot H_{\text{board}}$ (Mục 8.3.3).
4. **Vì sao loại bỏ một số phương pháp khác trong giáo trình (chọn lọc thay vì dùng hết)?**
   - **Lọc miền tần số FFT / Notch (Chương 4):** Bàn cờ có hoa văn caro tuần hoàn mạnh trong miền tần số — lọc thông thấp/Notch sẽ làm mờ chính biên ô cờ và quân cờ.
   - **Unsharp Masking / Cân bằng trắng Gray-World / Gamma cứng:** Làm sắc quá tay gây viền giả quanh quân kim loại phản sáng; Gray-World có thể làm lệch màu khi mặt bàn/nền chiếm diện tích lớn đơn sắc (vd bàn xanh lá hoặc sàn gạch vàng).
   - **Phân ngưỡng Otsu toàn cục (Chương 2):** Dễ vỡ khi có bóng đổ và vân gỗ; thay bằng YOLO-Seg + Hình thái học + Hough cho độ ổn định 100% trên mọi mặt bàn.
