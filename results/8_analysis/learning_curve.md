# Bước 8b: đường học của phương pháp

H tăng từ 0,6054 khi dùng 25% dữ liệu huấn luyện lên 0,6455 khi dùng toàn bộ, nhưng tăng chậm dần: từ 75% lên 100% chỉ thêm 0,0038 (khoảng tin cậy 95%: 0,0018 đến 0,0068). Khớp đường lũy thừa cho thấy gấp đôi số bài của mức 100% chỉ đưa H lên khoảng 0,6509.

Mỗi lần thử giữ nguyên phần kiểm tra của cách chia và chỉ lấy một tỷ lệ các nhóm bài công bố làm dữ liệu huấn luyện (cùng một tập con cho mọi lần thử), huấn luyện lại cả hai bộ mã hóa với hai seed và khai phá lại luật trên tập con đó. Số vòng học lấy cố định theo `model.SETTINGS` ở mọi tỷ lệ, nên điểm ở 100% (0,6455) hơi thấp hơn điểm đánh giá chéo ở bước 6, nơi số vòng học được chọn riêng cho từng phần. Khoảng tin cậy 95% của chênh lệch so với 100% lấy mẫu lại theo nhóm bài 1000 lần.

| Tỷ lệ dữ liệu huấn luyện | Số bài huấn luyện (xấp xỉ) | H | Chênh lệch so với 100% [khoảng tin cậy 95%] |
| --- | --- | --- | --- |
| 25% | 416 | 0,6054 | -0,0401 [-0,0472; -0,0337] |
| 50% | 831 | 0,6332 | -0,0123 [-0,0164; -0,0088] |
| 75% | 1247 | 0,6417 | -0,0038 [-0,0068; -0,0018] |
| 100% | 1663 | 0,6455 |  |

Đường lũy thừa H = a − b·n^(−c), với n là số bài huấn luyện, được khớp qua bốn điểm trên. Để kiểm tra, khớp chỉ ba điểm đầu rồi dự đoán điểm 100%: kết quả 0,6457 so với 0,6455 đo được. Mỗi lần đo huấn luyện trên hai phần ba số bài có nhãn (khoảng 1663 bài ở mức 100%); mô hình nộp huấn luyện trên cả 2494 bài, ứng với dòng đầu của bảng dưới.

| Số bài huấn luyện | H dự đoán |
| --- | --- |
| 2494 | 0,6492 |
| 3326 | 0,6509 |
| 6652 | 0,6533 |
| tiệm cận (số bài rất lớn) | 0,6552 |
