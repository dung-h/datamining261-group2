# Assignment Data Mining 261 (Group 2)

Bài toán: mỗi bài báo khoa học có một nhãn từ 1 đến 5, cho biết người chấm muốn đọc bài đó đến đâu (nhãn 2 trở lên là
"đáng đọc"). Cần chọn ra một danh sách bài nên đọc từ 596 bài của tập kiểm tra và xếp thứ tự ưu tiên. Danh sách được chấm
bằng điểm H, gộp hai thước đo:

- Q: các bài trong danh sách hữu ích đến đâu (điểm nhãn trung bình, bài đứng trước được tính nặng hơn);
- R: danh sách bắt được bao nhiêu phần trong số các bài đáng đọc.

H = 2QR/(Q+R), nên danh sách chỉ đạt H cao khi cả Q và R đều cao.

Kho mã chạy trọn một quy trình khai phá dữ liệu gồm tám bước, từ tệp zip của cuộc thi đến tệp nộp và phần phân tích lỗi.
Tệp nộp `results/7_submit/submission.csv` gợi ý 375 bài. Đánh giá chéo (chia dữ liệu huấn luyện thành các phần, huấn luyện
trên một số phần và chấm trên phần còn lại) cho H = 0,6462. Phân tích chi tiết nằm ở [`docs/ANALYSIS.md`](docs/ANALYSIS.md).

## Mục lục

1. [Cấu trúc thư mục](#cấu-trúc-thư-mục)
2. [Cài đặt và môi trường](#cài-đặt-và-môi-trường)
3. [Dữ liệu đầu vào](#dữ-liệu-đầu-vào)
4. [Chạy](#chạy)
5. [Quy trình tám bước](#quy-trình-tám-bước)
6. [Phương pháp phân lớp](#phương-pháp-phân-lớp)
7. [Kết quả đánh giá chéo](#kết-quả-đánh-giá-chéo)
8. [Dữ liệu và mô hình ngoài](#dữ-liệu-và-mô-hình-ngoài)
9. [Việc dùng văn bản và siêu dữ liệu của tập kiểm tra](#việc-dùng-văn-bản-và-siêu-dữ-liệu-của-tập-kiểm-tra)
10. [Giới hạn](#giới-hạn)

## Cấu trúc thư mục

```
data/        dữ liệu cuộc thi (tự đặt vào) và tóm tắt thu thập thêm
pipeline/    mã nguồn của tám bước; pipeline/frozen/ giữ đầu ra mạng đã lưu
results/     kết quả từng bước (tệp tóm tắt, bảng, hình)
docs/        phân tích chi tiết: kết luận, phát hiện, lỗi, đường học
```

- `pipeline/data.py`: đọc dữ liệu, chuẩn hóa tiêu đề, nhóm công bố, chia phần, các cột cơ bản.
- `pipeline/patterns.py`: giao dịch, mục phổ biến, luật kết hợp theo lớp, đặc trưng luật.
- `pipeline/model.py`: hai bộ mã hóa, đầu ra hai bước, cột phụ, hàm huấn luyện; `SETTINGS` ghi số vòng học đã chọn.
- `pipeline/decide.py`: quy tắc chọn và xếp danh sách.
- `pipeline/run_all.py`: chạy các bước theo thứ tự.
- `pipeline/frozen/`: cách chia (`splits.npz`), dự đoán ngoài mẫu và dự đoán cho bài kiểm tra, lựa chọn số vòng học ở
  từng phần (`settings.json`). `pipeline/frozen/keywords_v60/` giữ các mảng tương ứng của bản dùng từ khóa viết tay để
  bước 6 và bước 8 so sánh.
- `results/`: kết quả của từng bước. `results/1_prepare/papers.csv` (dữ liệu đã làm sạch) được tạo lại ở bước 1.
- `docs/ANALYSIS.md`: các kết luận, bảng phát hiện, phân tích lỗi và đường học.
- `data/`: dữ liệu cuộc thi (tự đặt vào) và tóm tắt thu thập thêm.

## Cài đặt và môi trường

Cần Python 3.11. Cài thư viện:

```bash
pip install -r requirements.txt
```

Phiên bản đã dùng: Python 3.11.16, torch 2.12.0 (CUDA 13.0), transformers 4.57.6, adapters 1.3.0, numpy 1.26.4,
pandas 2.3.3, scikit-learn 1.6.1, scipy 1.17.1, matplotlib 3.11.2.

Phần cứng đã dùng: CPU 20 lõi cho các bước 1–4 và 6–8; GPU NVIDIA RTX 5070 Ti 16 GB cho việc huấn luyện lại (bước 5).
Thời gian chạy ghi ở mục "Chạy".

Seed: mạng 20261021 và 20261022; chia phần 20261031.

## Dữ liệu đầu vào

Tải `assignment-data-mining-261.zip` từ trang cuộc thi và bỏ vào `data/`. Không cần giải nén: mã đọc thẳng từ tệp zip
(bên trong có `train.csv`, `Test.csv` và `Submission.csv`).
`data/abstracts_collected.csv` là tóm tắt thu thập thêm cho từng bài; nguồn, cách ghép và cách kiểm tra định danh ghi trong
`data/README.md`. Hai mô hình văn bản dùng sẵn được tải từ Hugging Face ở lần chạy đầu (xem mục "Dữ liệu và mô hình ngoài").

## Chạy

Sau khi cài đặt và đặt dữ liệu, chạy từ thư mục gốc của kho.

Cả quy trình trên CPU, bước 5 dùng đầu ra mạng đã lưu (khoảng 4 phút với 20 lõi):

```bash
python pipeline/run_all.py
```

Thêm huấn luyện lại lần học cuối trên GPU 16 GB (thêm khoảng 3 phút):

```bash
python pipeline/run_all.py --retrain
```

Nếu `pipeline/runs/final` đã có từ lần chạy trước, lệnh dừng và báo lỗi; đổi tên thư mục đó rồi chạy lại.

Thêm đường học trên GPU (thêm khoảng 50 phút):

```bash
python pipeline/run_all.py --curve
```

Tất cả, cộng chọn lại số vòng học và tạo dự đoán ngoài mẫu trên GPU (thêm khoảng 2 giờ):

```bash
python pipeline/run_all.py --full
```

Lệnh đầu tạo `results/7_submit/submission.csv`. Với `--retrain`, tệp `results/7_submit/retrained.csv` được so với tệp
này: trên máy đã dùng, xác suất học lại lệch tối đa 3·10⁻⁸ so với `pipeline/frozen/` (các mảng lưu ở dạng float32), cho
cùng 375 bài và cùng thứ tự. Mô hình tải từ Hugging Face ở lần chạy đầu, theo phiên bản cố định ghi trong
`pipeline/model.py`. Từng bước cũng chạy riêng được, theo lệnh ghi ở đầu mỗi tệp.

Phương án dùng từ khóa viết tay thay cho luật kết hợp (dùng ở bước 6 và 8 để so sánh) tạo từ các mảng lưu sẵn bằng:

```bash
python pipeline/submit.py --arrays pipeline/frozen/keywords_v60 --out results/7_submit/keywords_v60.csv
```

## Quy trình tám bước

Quy trình đi theo các pha thường dùng trong khai phá dữ liệu (CRISP-DM): hiểu dữ liệu, chuẩn bị, khai phá mẫu, xây mô
hình, đánh giá, ra quyết định. Mỗi bước ghi kết quả vào một thư mục con của `results/`; cuối mỗi tệp tóm tắt có mục
"Dùng cho các bước sau".

| Bước | Tệp trong `pipeline/` | Việc làm | Kết quả |
| --- | --- | --- | --- |
| 1. Chuẩn bị | `prepare.py` | đọc và làm sạch dữ liệu, ghép tóm tắt, tìm bài trùng | `results/1_prepare/quality.md` |
| 2. Khám phá | `explore.py` | phân bố nhãn, hội nghị và năm, khác biệt giữa tập huấn luyện và tập kiểm tra | `results/2_explore/` |
| 3. Khai phá mẫu | `patterns.py` | tìm luật kết hợp theo từng nhóm nhãn, tạo 6 cột số từ luật | `results/3_patterns/` |
| 4. Phân cụm | `clusters.py` | nhóm bài theo chủ đề (k-means), tìm bài lạ (LOF) | `results/4_clusters/` |
| 5. Phân lớp | `select_settings.py`, `train.py` | huấn luyện hai bộ mã hóa văn bản, dự đoán xác suất từng mức nhãn | `pipeline/frozen/` |
| 6. Đánh giá | `validate.py` | đánh giá chéo theo nhóm bài, khoảng tin cậy, H theo từng hội nghị | `results/6_evaluate/` |
| 7. Quyết định | `submit.py`, `decide.py` | chọn bài, xếp thứ tự, tạo tệp nộp | `results/7_submit/` |
| 8. Lỗi và giới hạn | `errors.py`, `learning_curve.py` | điểm trần, nơi mất điểm, độ chuẩn của xác suất, đường học | `results/8_analysis/` |

## Phương pháp phân lớp

Mô hình đọc tiêu đề của mỗi bài, cộng với một số thông tin phụ, rồi dự đoán xác suất của từng mức nhãn. Từ xác suất đó,
quy tắc quyết định tạo ra danh sách.

1. **Thông tin vào cho mỗi bài** gồm tiêu đề và 16 số phụ.
   - Mười số cơ bản: hội nghị (mỗi hội nghị một cột 0/1), năm, và với tiêu đề cũng như tóm tắt: có hay không, và logarit số từ.
   - Sáu số từ luật kết hợp. Luật kết hợp có dạng "tiêu đề chứa cụm này thì thường đáng đọc". Với mỗi nhóm nhãn (đáng đọc,
     bị bỏ qua, mức 4–5), hai số được lấy ra: độ nâng lớn nhất trong các luật khớp bài (độ nâng cho biết luật làm tỷ lệ
     nhóm đó tăng bao nhiêu lần so với tỷ lệ chung) và số luật khớp bài.
   - Luật chỉ được tìm trên phần huấn luyện. Với chính các bài huấn luyện, sáu số này được tính chéo qua 3 phần, để một
     bài không bao giờ nhận luật tìm ra từ nhãn của chính nó.
2. **Hai bộ mã hóa tiêu đề** biến mỗi tiêu đề thành một dãy số. SPECTER2 được huấn luyện sẵn trên bài báo khoa học, dựa
   vào quan hệ trích dẫn. Qwen3-Embedding-0.6B là mô hình văn bản tổng quát. Cả hai chỉ được tinh chỉnh nhẹ: với
   SPECTER2 là một mô-đun nhỏ gắn thêm (bộ thích nghi) và hai lớp cuối; với Qwen là LoRA (học thêm vài ma trận nhỏ trong
   các lớp chú ý) và hai lớp cuối.
3. **Đầu ra** gồm hai nhánh. Nhánh thứ nhất ước lượng `r`, xác suất bài đáng đọc (nhãn lớn hơn 1). Nhánh thứ hai, chỉ xét
   khi bài đáng đọc, ước lượng xác suất của các mức 2, 3, 4, 5. Hai nhánh được huấn luyện cùng lúc. Xác suất cuối là
   trung bình của 4 mô hình (2 bộ mã hóa × 2 giá trị khởi tạo ngẫu nhiên).
4. **Số vòng học** của mỗi bộ mã hóa, và việc có giới hạn độ lớn gradient hay không, được chọn bằng kiểm chứng lồng
   nhau: trong phần huấn luyện, giữ lại một phần ba số nhóm bài, thử 1–6 vòng học cùng hai cách (giới hạn ở chuẩn 1 hoặc
   không giới hạn), rồi chọn tổ hợp có log-likelihood tốt nhất. Trên toàn bộ dữ liệu, kết quả là SPECTER2 4 vòng, Qwen 2
   vòng, không giới hạn (`pipeline/frozen/settings.json`).
5. **Quyết định** lấy thẳng từ cách tính điểm.
   - Chọn bài theo `r`.
   - Xếp các bài được chọn theo độ hữu ích kỳ vọng `E[(nhãn−1)/4]`.
   - Chọn độ dài danh sách sao cho H kỳ vọng lớn nhất, tính từ xác suất của mô hình trên chính các bài kiểm tra; việc
     này không dùng nhãn.
   - Bài được gợi ý nhận điểm `1 + 9 × độ hữu ích kỳ vọng`, bài không được gợi ý nhận 0.

## Kết quả đánh giá chéo

Dữ liệu huấn luyện được chia theo nhóm bài trùng nhau theo bốn cách, mỗi cách 3 phần. H tính riêng trong từng phần rồi
lấy trung bình. Khoảng trong ngoặc là khoảng tin cậy 95% của chênh lệch so với phương pháp đầy đủ, ước lượng bằng cách
lấy mẫu lại các nhóm bài 1000 lần.

| Phương án | H | Q | R | Chênh lệch H [khoảng 95%] |
| --- | --- | --- | --- | --- |
| Phương pháp đầy đủ | 0,6462 | 0,532 | 0,823 | |
| Từ khóa viết tay thay cho luật kết hợp (`pipeline/frozen/keywords_v60/`) | 0,6461 | 0,534 | 0,819 | −0,0001 [−0,0020; +0,0015] |
| Chỉ SPECTER2 | 0,6397 | 0,534 | 0,799 | −0,0066 [−0,0108; −0,0034] |
| Chỉ Qwen | 0,6392 | 0,530 | 0,807 | −0,0070 [−0,0108; −0,0023] |
| Xếp theo `r` thay vì độ hữu ích kỳ vọng | 0,6436 | 0,529 | 0,823 | −0,0027 [−0,0039; −0,0016] |
| Độ dài cố định 356/596 | 0,6453 | 0,555 | 0,771 | −0,0009 [−0,0053; +0,0010] |
| TF-IDF và hồi quy logistic trên tiêu đề | 0,6044 | 0,450 | 0,922 | −0,0418 [−0,0492; −0,0342] |
| Gợi ý mọi bài | 0,5876 | 0,416 | 1,000 | −0,0586 [−0,0668; −0,0511] |

Cách đọc bảng:
- Dùng cả hai bộ mã hóa và xếp theo độ hữu ích kỳ vọng đều tăng H rõ rệt, vì khoảng tin cậy của chênh lệch nằm hẳn ở phía âm.
- Luật kết hợp và từ khóa viết tay cho H gần như bằng nhau (chênh −0,0001, khoảng tin cậy từ −0,0020 đến +0,0015). Kho mã giữ luật vì
  chúng được tìm tự động từ dữ liệu huấn luyện, không cần danh sách từ khóa chọn tay.
- Chọn độ dài danh sách theo H kỳ vọng và dùng độ dài cố định cho kết quả gần bằng nhau.

Theo hội nghị, H cao nhất ở LPNMR (0,789) và ICLP (0,743), thấp nhất ở CAV (0,594) và LICS (0,523). Tập kiểm tra không có
bài ICLP, và 68% bài của nó thuộc CAV và LICS, hai hội nghị khó nhất.

Phân tích lỗi, điểm trần, đường học và các phát hiện dẫn đến lựa chọn thiết kế nằm ở [`docs/ANALYSIS.md`](docs/ANALYSIS.md).

## Dữ liệu và mô hình ngoài

Mô hình dùng sẵn được tải từ Hugging Face, đúng phiên bản ghi trong `pipeline/model.py`:

| Thành phần | Nguồn | Vai trò |
| --- | --- | --- |
| `allenai/specter2_base` và bộ thích nghi `allenai/specter2_regression` | Singh và cộng sự, SciRepEval, EMNLP 2023 (doi:10.18653/v1/2023.emnlp-main.338) | bộ mã hóa văn bản khoa học, được tinh chỉnh trên tiêu đề |
| `Qwen/Qwen3-Embedding-0.6B` | Zhang và cộng sự, Qwen3 Embedding, arXiv:2506.05176 | bộ mã hóa thứ hai, tinh chỉnh bằng LoRA (Hu và cộng sự, ICLR 2022, arXiv:2106.09685) |
| thư viện `adapters` 1.3.0 | Poth và cộng sự, EMNLP 2023 Demos (doi:10.18653/v1/2023.emnlp-demo.13) | nạp và huấn luyện bộ thích nghi của SPECTER2 |
| khai phá luật kết hợp | Agrawal và Srikant, Fast Algorithms for Mining Association Rules, VLDB 1994 | ý tưởng gốc của sáu số từ luật ở bước 3 |

Dữ liệu ngoài duy nhất là tóm tắt của từng bài, thu thập từ các nguồn công khai ghi trong `data/README.md` (Semantic
Scholar, OpenAIRE, OpenAlex, Crossref, kỷ yếu và trang của tác giả). Tóm tắt không đi vào hai bộ mã hóa. Mô hình chỉ dùng
hai số suy ra từ nó: bài có tóm tắt hay không, và độ dài tóm tắt. Không dùng nhãn hay điểm của người khác, và không dùng
dữ liệu có nhãn nào ngoài tệp huấn luyện của cuộc thi.

## Việc dùng văn bản và siêu dữ liệu của tập kiểm tra

Nhãn của tập kiểm tra bị ẩn, và không bước nào dùng nhãn hay điểm công khai của nó. Văn bản và siêu dữ liệu của bài kiểm
tra được dùng theo bốn cách, không cách nào cần nhãn:

| Cách dùng | Ở bước | Có ảnh hưởng đến điểm ưu tiên không |
| --- | --- | --- |
| Tiêu đề, hội nghị, năm, độ dài tiêu đề và tóm tắt của từng bài kiểm tra là thông tin vào của mô hình | 5 | Có. Đây là cách dự đoán thông thường. |
| Độ dài danh sách được chọn để H kỳ vọng lớn nhất, tính trên xác suất mô hình dự đoán cho 596 bài kiểm tra | 7 | Có. Nó quyết định số bài có điểm khác 0 (375 bài). |
| Phân cụm theo chủ đề (TF-IDF) được khớp trên tiêu đề và tóm tắt của cả bài huấn luyện lẫn bài kiểm tra | 4 | Không. Kết quả chỉ để mô tả, mô hình không dùng. |
| So sánh phân bố hội nghị, năm và loại bản ghi giữa tập huấn luyện và tập kiểm tra | 2 | Không. Chỉ để phát hiện hai tập khác nhau (tập kiểm tra không có ICLP; CAV và LICS chiếm 68%). |

Các hằng số chuẩn hóa (năm trừ 2020 rồi chia 5, độ dài chia cho một hằng số cố định) không tính từ tập kiểm tra. Luật
kết hợp chỉ được tìm trên bài huấn luyện. Nhóm bài trùng chỉ dùng để chia phần trong tập huấn luyện.

## Giới hạn

- Cùng 2.494 nhãn đã được dùng để phát triển và so sánh nhiều phương án trước khi chốt phương pháp, nên H đánh giá chéo
  có thể cao hơn điểm trên dữ liệu mới.
- Nửa công khai của tập kiểm tra chỉ có 298 bài. Mô phỏng ở bước 8 cho độ lệch chuẩn của H trên nửa đó là 0,020, lớn
  hơn khoảng cách giữa các phương án gần nhau, nên điểm công khai không đủ để phân xử giữa chúng.
- Đường học dùng cùng số vòng học cố định (`model.SETTINGS`) cho mọi lượng dữ liệu.
- Huấn luyện trên GPU khác hoặc phiên bản thư viện khác có thể cho xác suất lệch rất nhỏ.
