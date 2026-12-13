# Bước 6: đánh giá chéo

Phương pháp đầy đủ đạt H = 0,6462 trong đánh giá chéo. 5 trong 7 phương án so sánh có H thấp hơn rõ (khoảng tin cậy 95% của chênh lệch nằm hoàn toàn dưới 0); các phương án còn lại tương đương trong sai số đo.

Mỗi bài trong tập huấn luyện được chấm bằng mô hình không thấy nhãn của nhóm bài chứa nó. Bốn cách chia theo nhóm công bố, mỗi cách ba phần; các số dưới đây là trung bình trên 12 phần. Q là chất lượng trung bình có trọng số vị trí của danh sách được gợi ý, R là tỷ lệ bài đáng đọc (nhãn 2–5) được gợi ý, và H = 2QR / (Q + R) là thước đo của cuộc thi. Khoảng trong ngoặc vuông là khoảng tin cậy 95% của chênh lệch H so với phương pháp đầy đủ, lấy mẫu lại theo nhóm bài 1000 lần.

| Phương án | H | Q | R | Chênh lệch H so với phương pháp đầy đủ [khoảng tin cậy 95%] |
| --- | --- | --- | --- | --- |
| Phương pháp đầy đủ | 0,6462 | 0,532 | 0,823 |  |
| Chỉ SPECTER2 | 0,6397 | 0,534 | 0,799 | -0,0066 [-0,0108; -0,0034] |
| Chỉ Qwen | 0,6392 | 0,530 | 0,807 | -0,0070 [-0,0108; -0,0023] |
| TF-IDF và hồi quy logistic trên tiêu đề | 0,6044 | 0,450 | 0,922 | -0,0418 [-0,0492; -0,0342] |
| Độ dài cố định 356/596 | 0,6453 | 0,555 | 0,771 | -0,0009 [-0,0053; +0,0010] |
| Gợi ý mọi bài | 0,5876 | 0,416 | 1,000 | -0,0586 [-0,0668; -0,0511] |
| Xếp theo xác suất đáng đọc thay vì độ hữu ích kỳ vọng | 0,6436 | 0,529 | 0,823 | -0,0027 [-0,0039; -0,0016] |
| Từ khóa viết tay thay cho luật kết hợp | 0,6461 | 0,534 | 0,819 | -0,0001 [-0,0020; +0,0015] |

Giải thích các phương án: "độ dài cố định 356/596" gợi ý đúng 356 trong 596 bài (khoảng 60%) thay vì chọn độ dài theo H kỳ vọng; "xếp theo xác suất đáng đọc" giữ nguyên bài được chọn nhưng đổi thứ tự; "từ khóa viết tay" thay sáu đặc trưng luật bằng danh sách từ khóa soạn tay, là phương pháp của bài nộp số 60.

## Theo hội nghị (phương pháp đầy đủ)

H cao nhất ở LPNMR (0,789) và thấp nhất ở LICS (0,523); hai hội nghị khó nhất là CAV và LICS, chiếm 68% tập kiểm tra.

| Hội nghị | Số bài | Tỷ lệ đáng đọc | H | Q | R |
| --- | --- | --- | --- | --- | --- |
| cav | 657 | 0,543 | 0,5942 | 0,484 | 0,774 |
| iclp | 456 | 0,743 | 0,7429 | 0,606 | 0,961 |
| kr | 661 | 0,732 | 0,6929 | 0,561 | 0,907 |
| lics | 604 | 0,523 | 0,5228 | 0,410 | 0,723 |
| lpnmr | 116 | 0,819 | 0,7889 | 0,676 | 0,952 |
