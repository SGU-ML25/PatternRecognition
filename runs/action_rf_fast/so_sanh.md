# So sánh bộ phân loại hành động trên dữ liệu 30 FPS (2026-12-17)

Dữ liệu: 3 phiên `ttien_*` (30 FPS, 1 người, 1 m và 2 m, khung ngang 4:3). Nhãn trái/phải đã tự đảo theo góc nghiêng thật
ở 15 đoạn (7 + 8) vì người quay hạ nhầm tay so với chữ nhắc; phiên 22:05 đúng quy ước.
Kiểm chéo bỏ một phiên (LOSO), đánh giá theo từng khung ở lưới 30 FPS. Thời gian nhận ra = từ lúc nhãn bắt đầu đến khi dự đoán đúng 2 khung liên tiếp
(nhãn bắt đầu khi người quay thường đã đang vào tư thế nên chỉ dùng để SO SÁNH các phương pháp).

| Phương pháp | Macro-F1 | trái (s) | phải (s) | bổ nhào (s) | vỗ (s) |
|---|---|---|---|---|---|
| GRU từng khung | 0,868 | 0,03 | 0,07 | 0,03 (bỏ sót 5/12) | 0,03 |
| Random Forest 0,4 s | 0,917 | 0,17 | 0,33 | 0,20 | 0,03 |
| **Random Forest 0,3 s (đã cài)** | 0,912 | 0,17 | 0,27 | 0,17 | 0,03 |
| Random Forest 0,2 s | 0,896 | 0,17 | 0,23 | 0,08 | 0,07 |
| (tham chiếu) RF 0,4 s trên dữ liệu 5 FPS cũ | 0,876 | — | — | — | — |

Chi tiết RF 0,3 s: `results.json`, `log.txt` (ma trận nhầm lẫn, từng fold). GRU: `runs/action_seq/results.json`.
Hạn chế: một người, ba phiên; chưa kiểm tra người lạ; thời gian nhận ra tính từ nhãn chứ không từ lúc bắt đầu chuyển động.
Bản Random Forest cũ giữ ở `checkpoints/action/action_clf_old.joblib`.
