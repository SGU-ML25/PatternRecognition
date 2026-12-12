# Phương án: thêm model phân loại hành động

Ngày chốt: 2026-11-27. Trạng thái: **mới là thiết kế, chưa cài đặt, chưa thử nghiệm**.
Liên quan: `report/KE_HOACH_CONG_VIEC.md` (mục B).

## 1. Hiện trạng

- Model pose (SimpleBaseline ResNet18, tự train, COCO AP 61.8) xuất 17 khớp `(x, y, độ tin cậy)`.
- Điều khiển bằng **công thức hình học** (`server/controls.py`); chưa có model phân loại hành động.
- Công thức vỗ cánh **chưa được kiểm chứng với người thật**.

### Lỗi đã thấy ở công thức vỗ cánh

Chạy giả lập (hai tay vẫy đều ±45°, không nhiễu, chưa qua lọc One-Euro), giá trị `flap` lớn nhất (0–1):

| Chu kỳ một nhịp | 10 fps | 15 fps | 30 fps |
|---|---|---|---|
| 2,0 s | 0,66 | 0,82 | 0,94 |
| 1,0 s | 0,55 | 1,00 | 1,00 |
| 0,7 s | 0,20 | 1,00 | 1,00 |
| 0,5 s | 0,55 | 0,14 | 1,00 |
| 0,35 s | 0,23 | 1,00 | 1,00 |
| Đứng yên | 0,00 | 0,00 | 0,00 |

Nguyên nhân: vận tốc tính giữa khung cũ nhất và mới nhất của **8 khung** gần nhất, nên kết quả phụ thuộc fps.
Hướng sửa (chưa làm): lấy cửa sổ theo thời gian (khoảng 0,15–0,2 s), chạy lại giả lập để chọn giá trị.

## 2. Phương án chọn: kết hợp

| Hành động | Cách xử lý | Lý do |
|---|---|---|
| Rẽ, bổ nhào | Giữ công thức | Phản ứng nhanh, cho giá trị liên tục |
| Vỗ cánh | Model phân loại trên chuỗi khớp | Là chuyển động theo thời gian |

So sánh trong báo cáo: **chỉ công thức / chỉ model / kết hợp** theo độ chính xác, độ trễ, tỉ lệ báo nhầm.

## 3. Đầu vào, đầu ra của bộ phân loại

- Khớp dùng: 2 vai, 2 khuỷu, 2 cổ tay (hông có thể thử thêm). Mỗi khớp `x, y, độ tin cậy`.
- Cửa sổ khởi điểm: 0,8 s, lấy mẫu lại 12 khung ở 15 Hz → 12 × 18 = 216 số. Thử thêm 0,4 và 0,6 s.
- Tiền xử lý: nội suy theo thời gian; dời gốc về trung điểm hai vai; chia cho độ rộng vai (trung vị trong cửa sổ);
  khớp có độ tin cậy < 0,3 đặt toạ độ 0, giữ độ tin cậy.
- Bắt đầu với **đặc trưng tính sẵn** (trung bình, độ lệch chuẩn, vận tốc của góc tay, `spread`, độ nâng tay)
  + SVM / Random Forest / MLP. Nâng cao: 1D-CNN / LSTM trên chuỗi 12 × 18.
- Đầu ra: xác suất 5 lớp `đứng yên/khác`, `rẽ trái`, `rẽ phải`, `vỗ cánh`, `bổ nhào`.
- Tăng dữ liệu lật ngang phải đổi cả khớp trái/phải **và** nhãn rẽ trái/phải.

## 4. Luồng hoạt động (webcam)

```
web/pose.js: khung webcam → cắt 3:4, cạnh dài 480 px → JPEG 0,8 → WebSocket /ws/pose (stop-and-wait)

server: vùng cắt theo khung trước → 256×256 → model pose (ảnh gốc + lật) → 17 khớp → One-Euro
        ├─► công thức ──────────────────────────────┐
        └─► bộ đệm 0,8 s → tiền xử lý → phân loại ──┴─► kết hợp → JSON (bank, flap, dive)

web/main.js: lấy lệnh mới nhất → làm mượt → vật lý bay → vẽ
```

- Mỗi kết nối có một bộ đệm riêng (tạo trong `ws_pose`, `server/app.py`).
- Hàm tạo đặc trưng **dùng chung** cho train và chạy thật.
- Giữ nguyên tên trường `bank`, `flap`, `dive` thì không cần sửa game.
- Chống nhấp nháy: ngưỡng xác suất (thấp thì coi là `đứng yên`), cần 2–3 dự đoán liên tiếp mới đổi lớp.

## 5. Dữ liệu

Tự thu bằng webcam. Dữ liệu công khai (NTU RGB+D 120, NATOPS, UAV-GESTURE) mới xem qua kết quả tìm kiếm,
chưa thấy bộ khớp 5 lớp; chỉ dùng làm phần phụ.

**Lưu mỗi khung:** thời gian, đủ 17 khớp, kích thước ảnh, nhãn, tên người (mã hoá), mã lượt quay. Lưu kèm video gốc.

**Số lượng (ước lượng, kiểm lại bằng đường cong học):**

| Mức | Số người | Mỗi người |
|---|---|---|
| Thử nghiệm | 1 | ~10 phút |
| Đủ cho đồ án | 3–5 | ~15 phút, 2–3 lượt |

Mỗi hành động 30–50 lần lặp/người. Đổi khoảng cách (~1 m, ~2 m), ánh sáng, quần áo, tốc độ và biên độ.
Lớp `đứng yên/khác` phải có cử động linh tinh (gãi đầu, hạ tay, bước qua lại).

## 6. Gắn nhãn

**Định nghĩa** (trái/phải theo cơ thể người chơi, không theo hình lật gương):

| Nhãn | Định nghĩa |
|---|---|
| `rẽ trái` | Hai tay dang, tay trái thấp hơn |
| `rẽ phải` | Hai tay dang, tay phải thấp hơn |
| `vỗ cánh` | Hai tay dang, đưa lên xuống liên tục |
| `bổ nhào` | Hai tay khép sát thân, thấp hơn vai |
| `đứng yên/khác` | Dang ngang giữ yên và mọi cử động khác |

**Tự động theo hiệu lệnh:** chuẩn bị 2 s → ghi 5 s (bỏ 0,7 s đầu) → nghỉ; thứ tự ngẫu nhiên; có phím huỷ đoạn.
Không dùng công thức hiện tại để sinh nhãn.

**Nhãn cửa sổ:** theo hành động ở cuối cửa sổ; giữ nếu chiếm ≥ 70% cửa sổ, ngược lại bỏ khỏi tập train.
Tập test chơi tự do giữ cả đoạn chuyển, gắn tay vào CSV (`bắt đầu, kết thúc, nhãn`).

**Kiểm tra:** vẽ tín hiệu tô màu theo nhãn; xem lại video ở đoạn công thức bất đồng với nhãn; loại đoạn mất vai;
chỉ sửa nhãn khi video cho thấy sai; không sửa tập test sau khi xem kết quả (nếu sửa thì ghi rõ).

**Chia train/test:** theo người (giữ riêng ít nhất 1 người); nếu chỉ có 1 người thì theo lượt quay và ghi hạn chế.
Không trộn ngẫu nhiên từng khung.

## 7. Việc cần làm

- [ ] Tạo lại `.venv` (đang hỏng: tạo bằng Python 3.14, máy đã lên 3.15):
      `uv venv --python 3.12 --clear .venv && uv pip install --python .venv/bin/python -r requirements.txt`
- [ ] Lấy checkpoint 20 epoch từ `results.zip` (`checkpoints/resnet18/` là bản 3 epoch):
      `unzip -j results.zip out/resnet18/best.pt -d runs/20261002-1405_resnet18_kaggle/resnet18/`
- [ ] Viết `scripts/record_session.py`
- [ ] Quay thử ~10 phút, kiểm tra dữ liệu và nhãn
- [ ] Quay đầy đủ 3–5 người
- [ ] Sửa lỗi fps của công thức vỗ cánh
- [ ] Train bộ phân loại, tích hợp vào server
- [ ] So sánh 3 phương án, vẽ đường cong học
