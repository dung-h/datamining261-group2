# Phân tích chi tiết

Tài liệu này giải thích kết quả sau khi đã chạy quy trình: mô hình làm được đến đâu, mất điểm ở đâu, và cần thêm dữ
liệu hay không. Cách cài đặt, cách chạy và mô tả phương pháp nằm ở [`README.md`](../README.md). Số liệu gốc nằm trong
`results/`.

Các thuật ngữ dùng trong tài liệu:
- H là điểm chung của danh sách gợi ý, gộp Q (độ hữu ích của các bài trong danh sách) và R (tỷ lệ bài đáng đọc được đưa
  vào danh sách). H càng cao càng tốt, tối đa là 1.
- Bài đáng đọc là bài có nhãn từ 2 đến 5. Nhãn 1 là bài người chấm bỏ qua.
- Đánh giá chéo: chia dữ liệu huấn luyện thành các phần, huấn luyện trên một số phần và chấm trên phần còn lại.

## Câu hỏi và bốn kết luận

Câu hỏi: dựa vào thông tin có sẵn về một bài báo (tiêu đề, tóm tắt, hội nghị, năm), đoán được sở thích đọc của người
chấm đến mức nào, và phần còn thiếu nằm ở đâu?

1. **Tiêu đề là nguồn thông tin chính.** Hai bộ mã hóa văn bản tinh chỉnh trên tiêu đề cho H = 0,6462, trong khi TF-IDF
   kết hợp hồi quy logistic cho 0,6044. Bỏ một trong hai bộ mã hóa làm H giảm khoảng 0,007. Thay luật kết hợp bằng
   danh sách từ khóa viết tay cho H gần như bằng nhau.
2. **Chỗ mất điểm nhiều nhất là việc chọn bài, không phải việc xếp thứ tự.** Nếu xếp các bài đã chọn theo nhãn thật,
   H tăng lên 0,6626 (+0,016). Nếu chọn đúng mọi bài đáng đọc nhưng vẫn xếp theo mô hình, H tăng lên 0,7542 (+0,108).
   Cả hai phép thử đều chỉ thay một nửa quyết định, nên chúng không tách riêng được ảnh hưởng của từng khâu.
3. **Thêm nhãn của cùng người chấm giúp ít.** Mỗi lần đo huấn luyện trên khoảng 1.663 bài. Đường học dự đoán H = 0,6509
   khi gấp đôi số bài (3.326) và tiến dần đến 0,655. Nếu biết đúng mọi nhãn thì H tối đa là 0,768. Đường học được ngoại
   suy từ bốn điểm đo, với số vòng học cố định, nên các con số này là ước lượng gần đúng.
4. **Điểm công khai trên Kaggle dao động mạnh.** Mô phỏng trên dữ liệu huấn luyện cho thấy H của một nửa tập gồm 298 bài
   có độ lệch chuẩn 0,020, trong khi độ lệch chuẩn của chênh lệch giữa hai phương án chỉ là 0,0045. Vì vậy phương pháp
   được chọn bằng đánh giá chéo, không chọn theo điểm công khai.

## Từ phát hiện về dữ liệu đến lựa chọn thiết kế

Mỗi dòng ghi một điều quan sát được ở bước tương ứng và việc đã làm vì điều đó.

| Điều quan sát được | Bước | Việc đã làm |
| --- | --- | --- |
| `Test.csv` thực chất là tệp CSV nằm trong tệp RTF; 57 tiêu đề chứa ký tự HTML (ví dụ `&amp;`) | 1 | giải mã trước khi dùng |
| 11 nhóm bài trùng tiêu đề hoặc DOI (26 bài); trong tập huấn luyện còn 7 cặp gần trùng ở hai nhóm khác nhau, đều cùng nhãn | 1 | chia phần theo nhóm, để bài trùng luôn nằm cùng một phần; 7 cặp gần trùng không được gộp, nên có thể rơi vào hai phần khác nhau (14 trong 2.494 bài) |
| Tìm được tóm tắt cho 3010/3090 bài từ nhiều nguồn công khai (`data/README.md`); 35 bản không khớp đúng bài | 1 | bỏ 35 bản đó; mô hình chỉ dùng hai số phụ: có tóm tắt hay không và độ dài |
| Mọi bản ghi kỷ yếu và sự kiện (71 bài) đều có nhãn 1 | 1, 3 | luật kết hợp tự tìm lại được điều này; cụm 8 ở bước 4 (kỷ yếu, hội nghị) có 15 bài kiểm tra và không bài nào được gợi ý |
| 63,8% bài là đáng đọc; theo hội nghị, tỷ lệ này từ 0,52 (LICS) đến 0,82 (LPNMR) | 2 | dùng hội nghị và năm làm hai số phụ |
| Tập kiểm tra không có ICLP; 68% (408/596) bài thuộc CAV và LICS | 2, 6 | báo H theo từng hội nghị; CAV và LICS là phần khó nhất |
| Có luật rất mạnh: cụm "answer set" trong tiêu đề → đáng đọc, "proceedings" → bị bỏ qua | 3 | dùng 6 số từ luật, tìm lại trong từng phần huấn luyện, thay cho danh sách từ khóa viết tay |
| Các cụm chủ đề có tỷ lệ đáng đọc từ 0,02 đến 0,87, nhưng cụm gần như không trùng với nhãn (ARI 0,034; chỉ số này là 0 khi ngẫu nhiên, 1 khi khớp hoàn toàn) | 4 | dùng bộ mã hóa văn bản thay cho nhãn cụm |
| Cụm 10 (64 bài) nói về xe tự hành, trùng chữ viết tắt CAV của hội nghị: 56 bài CAV (44 huấn luyện, 12 kiểm tra), hầu hết năm 2019–2020 | 4 | giữ nguyên; nhãn của chúng vẫn là đánh giá thật |
| Xác suất đáng đọc mà mô hình dự đoán khớp với tỷ lệ quan sát được (điểm Brier 0,164; đoán theo tỷ lệ chung cho 0,231, điểm Brier là sai số bình phương trung bình của xác suất, càng thấp càng tốt) | 8 | quy tắc chọn độ dài danh sách dùng thẳng xác suất của mô hình |

## Phân tích lỗi

Chi tiết nằm ở `results/8_analysis/summary.md`.

**Điểm trần và chỗ mất điểm.** Hai dòng giữa của bảng dưới thay một nửa quyết định của phương pháp bằng nhãn thật.

| Danh sách | H |
| --- | --- |
| Phương pháp | 0,6462 |
| Các bài mô hình chọn, xếp theo nhãn thật | 0,6626 |
| Chọn đúng mọi bài đáng đọc, xếp theo mô hình | 0,7542 |
| Điểm trần: nhãn thật, độ dài danh sách tốt nhất | 0,7681 |

**Phân biệt bài đáng đọc với bài không đáng đọc.** AUC đo khả năng này: đó là xác suất một bài đáng đọc bất kỳ được chấm
cao hơn một bài không đáng đọc bất kỳ (0,5 là ngẫu nhiên). AUC là 0,76 ở LICS, 0,79 ở CAV và 0,84–0,86 ở ICLP và LPNMR.

**Theo từng mức nhãn.** Mô hình gợi ý 98% bài mức 5 và 93% bài mức 4, nhưng chỉ 67% bài mức 2 và vẫn gợi ý 37% bài mức
1. Các lỗi tự tin nhất là bài lập trình tập trả lời (ICLP 2023) bị chấm mức 1: chủ đề này người chấm thường thích,
nhưng riêng những bài đó thì không (`results/8_analysis/mistakes.csv`).

**Độ nhất quán của nhãn.** Trong 25 cặp bài cùng một nhóm công bố, mọi cặp đều cùng đáng đọc hoặc cùng không đáng đọc,
và 84% cùng đúng một mức nhãn (ở cặp ngẫu nhiên cùng hội nghị, hai tỷ lệ này là 57% và 26%). Trong 25 cặp, 15 cặp đến từ
một nhóm sáu bản ghi trang bìa, đều nhãn 1. Trong 10 cặp còn lại, 6 cặp cùng đúng một mức.

## Đường học

Đường học cho biết H thay đổi thế nào khi dùng ít dữ liệu huấn luyện hơn (`results/8_analysis/learning_curve.md`). Phép đo
dùng cùng bốn cách chia như đánh giá chéo.

| Phần dữ liệu huấn luyện | Số bài xấp xỉ | H | Chênh so với 100% [khoảng 95%] |
| --- | --- | --- | --- |
| 25% | 416 | 0,6054 | −0,0401 [−0,0472; −0,0337] |
| 50% | 831 | 0,6332 | −0,0123 [−0,0164; −0,0088] |
| 75% | 1.247 | 0,6417 | −0,0038 [−0,0068; −0,0018] |
| 100% | 1.663 | 0,6455 | |

H vẫn tăng khi thêm dữ liệu, nhưng mỗi lần thêm tăng ít dần. Điểm 100% là 0,6455, thấp hơn 0,6462 của bảng đánh giá
chéo, vì đường học dùng số vòng học cố định (`model.SETTINGS`) còn đánh giá chéo chọn số vòng học riêng cho từng phần.
Một đường lũy thừa khớp với ba điểm đầu dự đoán đúng điểm cuối (0,6457 so với 0,6455). Khớp với cả bốn điểm, đường này
cho H = 0,6509 khi gấp đôi số bài huấn luyện và tiến dần đến 0,6552.
