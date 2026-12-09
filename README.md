# Gợi ý thứ tự đọc bài báo — Assignment Data Mining 261 (Group 2)

Bài toán: gán điểm ưu tiên đọc cho 596 bài báo khoa học, chấm bằng `H = 2QR/(Q+R)`. Q là độ hữu ích của danh sách gợi ý
có trọng số theo vị trí, R là tỷ lệ bài đáng đọc (nhãn 2–5) được đưa vào danh sách.

Tệp nộp cuối do `pipeline/submit.py` tạo ra: 376 bài được gợi ý, điểm công khai trên Kaggle 0,66703 (lần nộp 59577084).
Trên đánh giá chéo bốn cách chia theo nhóm công bố, H = 0,6461.

## Phương pháp

1. Mỗi bài có tiêu đề, hội nghị, năm và tóm tắt (thu thập thêm, xem `data/README.md`). Ngoài tiêu đề, mô hình nhận 88 số:
   hội nghị (one-hot), năm, và với tiêu đề và tóm tắt là có hay không, độ dài, 39 cờ từ khóa cố định.
2. Hai bộ mã hóa tiêu đề: SPECTER2 (học từ quan hệ trích dẫn giữa bài báo, kèm adapter hồi quy) và Qwen3-Embedding-0.6B
   (ngữ nghĩa tổng quát). Mỗi bộ được tinh chỉnh một phần nhỏ: adapter và hai lớp cuối với SPECTER2, LoRA và hai lớp cuối
   với Qwen.
3. Một đầu ra hai bước cho năm mức nhãn: một nhánh ước lượng `r = P(nhãn > 1)`, một nhánh thứ bậc ước lượng mức 2–5 khi
   bài đáng đọc. Huấn luyện chung bằng log-likelihood của năm mức. Xác suất cuối là trung bình đều của 2 bộ mã hóa × 2 seed.
4. Số vòng học và việc cắt gradient được chọn bằng kiểm chứng lồng nhau: trong phần huấn luyện, giữ lại một phần ba nhóm
   công bố, chọn ô có log-likelihood tốt nhất trong lưới 1–6 vòng × {cắt ở chuẩn 1, không cắt}. Trên toàn bộ dữ liệu, thủ
   tục chọn SPECTER2 3 vòng, Qwen 2 vòng, không cắt.
5. Quyết định suy ra từ độ đo: chọn bài theo `r`, xếp theo độ hữu ích kỳ vọng `E[(nhãn−1)/4]`, độ dài danh sách làm cực
   đại H kỳ vọng dưới mô hình. Độ dài được tính trên xác suất của chính các bài kiểm tra, không dùng nhãn.
   Điểm nộp của bài được gợi ý là `1 + 9 × độ hữu ích kỳ vọng`; bài không được gợi ý có điểm 0.

## Chạy lại

Đặt `assignment-data-mining-261.zip` vào `data/`, cài Python 3.11 và `requirements.txt`, rồi chạy từ thư mục gốc.

### 1. Tạo tệp nộp từ đầu ra mạng đã lưu (CPU, vài giây)

```bash
python pipeline/submit.py
```

Kết quả: `pipeline/out/submission.csv`, 376 bài được gợi ý,
sha256 `876819b6940efea1fa5b5fb38a6eca8fc8eb38e58b2016b278c5a7b52bea2a42`, trùng từng byte với tệp đã nộp.

### 2. Đánh giá chéo và so sánh (CPU, khoảng 1 phút với 20 lõi)

```bash
python pipeline/validate.py
```

Ghi `pipeline/out/validation.json` và in bảng ở mục Kết quả.

### 3. Huấn luyện lại lần học cuối trên toàn bộ dữ liệu (GPU 16 GB, khoảng 2 phút)

```bash
python pipeline/train.py --out pipeline/runs/final
```

```bash
python pipeline/submit.py --arrays pipeline/runs/final --out pipeline/out/retrained.csv --reference pipeline/out/submission.csv
```

Mô hình tải từ Hugging Face ở lần chạy đầu, theo phiên bản cố định ghi trong `pipeline/model.py`. Trên máy đã dùng,
xác suất học lại lệch tối đa 6·10⁻⁸ so với `pipeline/frozen/` (các mảng này lưu ở dạng float32), cho cùng 376 bài và
cùng thứ tự.

### 4. Chọn lại số vòng học và tạo dự đoán ngoài mẫu (GPU 16 GB, khoảng 2 giờ)

```bash
python pipeline/select_settings.py --out pipeline/runs/nested
```

Ghi `settings.json` và các mảng cùng dạng với `pipeline/frozen/`. Đánh giá các mảng mới bằng
`python pipeline/validate.py --arrays pipeline/runs/nested`.

## Kết quả đánh giá chéo

Bốn cách chia theo nhóm công bố, mỗi cách 3 phần; bài trùng tiêu đề hoặc trùng DOI luôn nằm cùng một phần. H tính trong
từng phần rồi lấy trung bình. Khoảng trong ngoặc là khoảng tin cậy 95% của chênh lệch so với phương pháp đầy đủ, lấy mẫu
lại theo nhóm công bố 1000 lần.

| Phương án | H | Q | R | Chênh lệch H [khoảng 95%] |
| --- | --- | --- | --- | --- |
| Phương pháp đầy đủ | 0,6461 | 0,534 | 0,819 | |
| Chỉ SPECTER2 | 0,6401 | 0,532 | 0,805 | −0,0060 [−0,0098; −0,0023] |
| Chỉ Qwen | 0,6369 | 0,531 | 0,797 | −0,0092 [−0,0128; −0,0046] |
| Xếp theo `r` thay vì độ hữu ích kỳ vọng | 0,6429 | 0,529 | 0,819 | −0,0032 [−0,0047; −0,0020] |
| Độ dài cố định 356/596 | 0,6446 | 0,555 | 0,769 | −0,0016 [−0,0052; +0,0013] |
| TF-IDF và hồi quy logistic trên tiêu đề | 0,6044 | 0,450 | 0,922 | −0,0417 [−0,0486; −0,0342] |
| Gợi ý mọi bài | 0,5879 | 0,416 | 1,000 | −0,0582 [−0,0662; −0,0507] |

Ghép hai bộ mã hóa và xếp theo độ hữu ích kỳ vọng đều giúp rõ. Quy tắc độ dài theo H kỳ vọng và độ dài cố định cho kết
quả tương đương.

## Cấu trúc

- `pipeline/data.py`: đọc dữ liệu, chuẩn hóa tiêu đề, nhóm công bố, chia phần, 84 đặc trưng từ khóa và độ dài.
- `pipeline/model.py`: hai bộ mã hóa, đầu ra hai bước, hàm huấn luyện; `SETTINGS` ghi số vòng học đã chọn.
- `pipeline/decide.py`: quy tắc chọn và xếp danh sách.
- `pipeline/select_settings.py`, `pipeline/train.py`, `pipeline/submit.py`, `pipeline/validate.py`: các bước ở mục Chạy lại.
- `pipeline/frozen/`: cách chia (`splits.npz`), dự đoán ngoài mẫu và dự đoán cho bài kiểm tra của phương pháp,
  lựa chọn số vòng học ở từng phần (`settings.json`).
- `data/`: dữ liệu cuộc thi (tự đặt vào) và tóm tắt thu thập thêm.

## Môi trường

Python 3.11.16, torch 2.12.0 (CUDA 13.0), transformers 4.57.6, adapters 1.3.0, numpy 1.26.4, pandas 2.3.3,
scikit-learn 1.6.1. GPU: NVIDIA RTX 5070 Ti 16 GB. Seed mạng 20261021 và 20261022; seed chia phần 20261031.

## Giới hạn

Cùng 2.494 nhãn đã được dùng để phát triển và so sánh nhiều phương án, nên H đánh giá chéo có thể cao hơn điểm trên dữ
liệu mới. Nửa công khai của Kaggle chỉ có 298 bài, độ lệch chuẩn của H khoảng 0,02, nên điểm công khai không được dùng
để chọn phương pháp. Huấn luyện trên GPU khác hoặc phiên bản thư viện khác có thể cho xác suất lệch nhỏ.
