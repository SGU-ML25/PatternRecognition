# Đánh giá hiệu năng: bộ phân loại hành động trên chuỗi khớp

Ngày chạy: 2026-12-10. Lệnh: `python scripts/train_action.py` (mặc định: thử cửa sổ 0,4 / 0,6 / 0,8 s × 4 model).
Kết quả gốc: `results.md`, `results.json`, `confusion.png` (cùng thư mục). Model: `checkpoints/action/action_clf.joblib`.

## 1. Thiết lập

| Mục | Giá trị |
|---|---|
| Dữ liệu | 5 session webcam tự quay (`data/sessions/`), 1 người, 3 session ở 1 m + 2 session ở 2 m, nhãn theo lịch (`guided`) |
| Lớp | `idle`, `left`, `right`, `flap`, `dive` |
| Đầu vào | 6 khớp (2 vai, 2 khuỷu, 2 cổ tay) trong cửa sổ nhân quả, lấy mẫu lại 12 mốc, chuẩn hoá theo vai |
| Đặc trưng | 72 đặc trưng tính sẵn (`analysis/action_window.py`) |
| Model thử | Logistic Regression, SVM (RBF), Random Forest, MLP |
| Đánh giá | Leave-one-session-out (5 fold); lật ngang chỉ áp dụng cho tập train của mỗi fold |
| Thêm | Train 1 m → test 2 m và ngược lại (khả năng chịu đổi khoảng cách) |
| Chỉ số chính | macro-F1 (các lớp không cân bằng: idle chiếm khoảng 40%) |

## 2. Kết quả

### 2.1 Tất cả cấu hình (macro-F1 LOSO)

| Cửa sổ | Cửa sổ dùng được | LogReg | SVM | RF | MLP |
|---|---|---|---|---|---|
| 0,4 s | 525 (8%) | 0,861 | 0,846 | **0,876** | 0,822 |
| 0,6 s | 1046 (17%) | 0,801 | 0,794 | 0,806 | 0,791 |
| 0,8 s | 1919 (31%) | 0,822 | 0,838 | **0,849** | 0,827 |

Random Forest tốt nhất ở cả 3 độ dài cửa sổ. Chênh lệch giữa các model nhỏ (≤ 0,05), nên với lượng dữ liệu này
**đặc trưng quan trọng hơn lựa chọn model**.

### 2.2 Model được chọn: Random Forest, cửa sổ 0,4 s

| Lớp | F1 | Recall | Nhầm nhiều nhất sang |
|---|---|---|---|
| idle | 0,93 | 0,92 | dive (9), flap (6) |
| left | 0,93 | 0,97 | dive (2) |
| right | 0,85 | 0,82 | idle (8) |
| flap | 0,85 | 0,88 | right (6) |
| dive | 0,82 | 0,81 | **flap (12)** |
| **macro** | **0,876** | | acc 0,886 |

- Lỗi lớn nhất: **dive → flap** (14%). Cả hai đều là tay đi xuống; cửa sổ ngắn không đủ phân biệt
  "khép tay rồi giữ" với "đập tay xuống".
- `right → idle` (12%) nhưng `left` gần như không nhầm: có thể người quay rẽ phải với biên độ nhỏ hơn.
  Chỉ một người nên không kết luận được.

### 2.3 Đổi khoảng cách

| Train → test | RF 0,4 s | RF 0,8 s |
|---|---|---|
| 1 m → 2 m | 0,849 | 0,851 |
| 2 m → 1 m | 0,706 | 0,675 |

Học ở gần rồi chạy ở xa ổn (gần bằng LOSO). Chiều ngược lại giảm khoảng 0,15–0,17: ở 1 m tay hay ra khỏi khung,
khớp mất nhiều hơn, và tập 2 m chỉ có 2 session.

### 2.4 Tốc độ (laptop, CPU, 1 cửa sổ)

| Bước | Thời gian |
|---|---|
| Cắt cửa sổ + lấy mẫu lại | < 0,01 ms |
| Tính 72 đặc trưng | 0,23 ms |
| RF `predict_proba` (`n_jobs=-1`, như đã lưu) | 18,4 ms |
| RF `predict_proba` (`n_jobs=1`) | 7,4 ms |
| Train (cả tập) | 0,2 s |

Ở 30 FPS mỗi khung có 33 ms, nên RF 18 ms là quá nặng nếu chạy mỗi khung.
**Khi tích hợp server cần đặt `n_jobs=1`** (7 ms), hoặc chỉ phân loại mỗi 2–3 khung, hoặc dùng LogReg
(macro-F1 0,861, kém RF 0,015, nhanh hơn nhiều lần).

### 2.5 So với công thức tay

Thí nghiệm riêng ở `report/feature_eval/ml_vs_formula.md` (cùng 5 session, cửa sổ 0,5 s, khác bộ đặc trưng):
công thức tay có macro-F1 0,588 và **F1 vỗ cánh 0,000**, còn các model học đạt 0,76–0,79.
Hai bảng **không so trực tiếp** được vì khác thiết lập, nhưng cùng kết luận: vỗ cánh cần model học.

## 3. Hạn chế (phải ghi trong báo cáo)

1. **FPS khi quay chỉ 4,2–5,6** (máy quay chạy model pose trên CPU, khoảng 170 ms/khung), trong khi game chạy khoảng 30 FPS.
   - 69–92% cửa sổ bị loại vì không đủ khung. Các cửa sổ 0,4 s còn lại chỉ là lúc máy chạy nhanh hơn bình thường,
     nên **số 0,876 có thể lạc quan** và **không so được giữa các độ dài cửa sổ** (script cũng cảnh báo).
   - Vỗ cánh khoảng 2–3 Hz bị lấy mẫu dưới tần số Nyquist (aliasing).
   - Model học ở khoảng 5 FPS, chạy thật ở khoảng 30 FPS: phân phối đặc trưng vận tốc có thể lệch.
2. **Một người duy nhất**, không có tập test người lạ. Kết quả là "khả năng tổng quát giữa các lần quay", không phải "giữa người".
3. Cửa sổ trượt bước 0,1 s nên các mẫu chồng lên nhau; số cửa sổ nhiều hơn số mẫu độc lập thực sự.
4. Nhãn gán theo lịch, không có video để kiểm tra lại (file `.npz` chỉ lưu khớp).
5. Chưa đo trên game thật: độ trễ phát hiện, tỉ lệ báo nhầm khi chơi, so sánh công thức / model / kết hợp.

## 4. Kết luận và bước tiếp

- Bộ phân loại hoạt động tốt trên dữ liệu hiện có: **macro-F1 0,85–0,88**, vượt rõ công thức tay ở lớp vỗ cánh.
- Random Forest tốt nhất nhưng chênh lệch nhỏ; LogReg là lựa chọn nhẹ hơn cho realtime.
- Để số liệu đáng tin hơn:
  1. Quay lại trên máy có GPU (≥ 15 FPS), rồi chạy lại script; khi đó so sánh được các độ dài cửa sổ.
  2. Thêm 2–4 người, đánh giá leave-one-person-out.
  3. Tích hợp vào server (RF với `n_jobs=1` hoặc LogReg) và đo trong game: độ trễ, báo nhầm, so 3 phương án.
