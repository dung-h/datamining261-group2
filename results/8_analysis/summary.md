# Bước 8a: phân tích lỗi và giới hạn của dữ liệu

Mọi số dùng dự đoán ngoài mẫu của bốn cách chia theo nhóm công bố, trung bình trên 12 phần kiểm tra.

## 1. Điểm trần và chỗ mất điểm

Chọn đúng mọi bài đáng đọc (giữ thứ tự của mô hình) nâng H từ 0,6462 lên 0,7542, tức tăng 0,108; xếp theo nhãn thật (giữ bài mô hình chọn) chỉ nâng lên 0,6626, tức tăng 0,016. Phần còn cải thiện được vì vậy nằm chủ yếu ở việc chọn bài đáng đọc. Hai phép thay này làm từng phần nên không tách được tác động riêng của từng khâu.

Điểm trần là H khi biết đúng nhãn mọi bài và chọn độ dài tốt nhất. Nó nhỏ hơn 1 vì Q chỉ bằng 1 khi mọi bài trong danh sách đều mức 5. Hai dòng cuối bằng nhau vì chọn đúng mọi bài đáng đọc rồi xếp theo nhãn thật đã là danh sách tốt nhất có thể.

| Danh sách | H |
| --- | --- |
| Phương pháp | 0,6462 |
| Chọn đúng mọi bài đáng đọc, xếp theo mô hình | 0,7542 |
| Mô hình chọn, xếp theo nhãn thật | 0,6626 |
| Chọn đúng mọi bài đáng đọc, xếp theo nhãn thật | 0,7681 |
| Điểm trần (nhãn thật, độ dài tốt nhất) | 0,7681 |

## 2. Lỗi theo mức nhãn, hội nghị, năm

Tỷ lệ được gợi ý tăng đều theo nhãn, từ 36,5% ở nhãn 1 đến 97,9% ở nhãn 5; các bài nhãn 1 được gợi ý là gợi ý nhầm. Mỗi bài xuất hiện một lần trong mỗi cách chia, nên mỗi bài được đếm bốn lần.

| nhãn | số lần | xác suất đáng đọc trung bình | tỷ lệ được gợi ý |
|---|---|---|---|
| 1 | 3612 | 0,449 | 0,365 |
| 2 | 2056 | 0,639 | 0,666 |
| 3 | 1752 | 0,718 | 0,819 |
| 4 | 1468 | 0,832 | 0,932 |
| 5 | 1088 | 0,898 | 0,979 |

AUC là xác suất một bài đáng đọc bất kỳ được mô hình chấm cao hơn một bài không đáng đọc bất kỳ (0,5 là đoán ngẫu nhiên, 1 là phân biệt hoàn hảo). Giữa các hội nghị, AUC thấp nhất ở LICS (0,758) và cao nhất ở LPNMR (0,862); giữa các nhóm năm AUC gần nhau.

| nhóm | số lần | tỷ lệ đáng đọc | AUC đọc hay bỏ |
|---|---|---|---|
| hội nghị CAV | 2628 | 0,543 | 0,788 |
| hội nghị ICLP | 1824 | 0,743 | 0,839 |
| hội nghị KR | 2644 | 0,732 | 0,800 |
| hội nghị LICS | 2416 | 0,523 | 0,758 |
| hội nghị LPNMR | 464 | 0,819 | 0,862 |
| năm 2019-2022 | 3888 | 0,631 | 0,819 |
| năm <=2018 | 2604 | 0,596 | 0,818 |
| năm >=2023 | 3484 | 0,677 | 0,804 |

Xác suất dự đoán khớp tỷ lệ thực tế ở hầu hết các khoảng (hiệu chỉnh tốt). Điều này cần thiết vì quy tắc chọn độ dài danh sách coi xác suất như thật. Điểm Brier (sai số bình phương trung bình của xác suất, càng thấp càng tốt) là 0,1641, so với 0,2310 khi chỉ đoán theo tỷ lệ nền.

| khoảng xác suất đáng đọc | số lần | dự đoán trung bình | tỷ lệ đáng đọc thật |
|---|---|---|---|
| 0,0–0,1 | 327 | 0,035 | 0,006 |
| 0,1–0,2 | 344 | 0,159 | 0,166 |
| 0,2–0,3 | 720 | 0,252 | 0,283 |
| 0,3–0,4 | 885 | 0,350 | 0,364 |
| 0,4–0,5 | 848 | 0,449 | 0,465 |
| 0,5–0,6 | 900 | 0,552 | 0,558 |
| 0,6–0,7 | 992 | 0,651 | 0,637 |
| 0,7–0,8 | 1252 | 0,752 | 0,746 |
| 0,8–0,9 | 1555 | 0,854 | 0,841 |
| 0,9–1,0 | 2153 | 0,948 | 0,934 |

## 3. Độ nhất quán của nhãn

25 cặp bài cùng nhóm công bố (cùng tiêu đề hoặc DOI): 100% cùng đáng đọc hay không, 84% cùng đúng một mức. Cặp ngẫu nhiên cùng hội nghị: 57% và 26%. 15 trong 25 cặp thuộc một nhóm 6 bản ghi trang bìa kỷ yếu, đều nhãn 1; trong 10 cặp còn lại, 60% cùng đúng một mức và 100% cùng đáng đọc hay không.

## 4. Nửa công khai của Kaggle phân xử được đến đâu

Điểm công khai trên 298 bài dao động nhiều so với khoảng cách giữa hai phương án gần nhau: độ lệch chuẩn của H trên nửa công khai là 0,0198. Hai phương án (từ khóa viết tay và luật kết hợp) có điểm công khai 0,66703 và 0,66114, chênh 0,00589, dù H đánh giá chéo của chúng gần bằng nhau; trong mô phỏng, 21% số lần có chênh lệch cỡ đó theo một chiều bất kỳ.

Cách mô phỏng, lặp 2000 lần: lấy ngẫu nhiên 596 bài có nhãn từ tập huấn luyện làm tập kiểm tra giả, lập danh sách trên cả 596 bài, rồi chỉ chấm điểm một nửa 298 bài như Kaggle. Dùng dự đoán ngoài mẫu của hai phương án (luật kết hợp và từ khóa viết tay); mô phỏng không huấn luyện lại mô hình.

| Đại lượng | Giá trị |
| --- | --- |
| Độ lệch chuẩn của H trên nửa công khai | 0,0198 |
| Độ lệch chuẩn của chênh lệch H giữa hai phương án | 0,0045 |
| Tỷ lệ mô phỏng có chênh lệch từ 0,0059 trở lên (theo một chiều bất kỳ) | 21% |

## 5. Lỗi tự tin nhất (cách chia chính)

Trong 15 bài nhãn 1 bị gợi ý nhầm với xác suất cao nhất, 8 bài thuộc ICLP, hội nghị có tỷ lệ đáng đọc cao (0,743), nên mô hình cho các bài này xác suất cao dù người chấm cho nhãn 1. Các bài nhãn 4–5 bị bỏ sót thuộc CAV, ICLP, KR, LICS, LPNMR. Bảng nêu sáu bài mỗi loại; đủ 30 bài trong `mistakes.csv`.

| loại lỗi | hội nghị | năm | nhãn | xác suất đáng đọc | tiêu đề |
|---|---|---|---|---|---|
| bỏ sót bài mức 4–5 | KR | 2019 | 5 | 0,130 | Artificial Intelligence in Medicine: Knowledge Representation and Tran |
| bỏ sót bài mức 4–5 | LICS | 2022 | 4 | 0,174 | Curry and Howard Meet Borel. |
| bỏ sót bài mức 4–5 | CAV | 2016 | 4 | 0,264 | Liveness of Randomised Parameterised Systems under Arbitrary Scheduler |
| bỏ sót bài mức 4–5 | CAV | 2020 | 4 | 0,306 | Collaborative Collision Avoidance for CAVs in Unpredictable Scenarios. |
| bỏ sót bài mức 4–5 | ICLP | 2023 | 4 | 0,307 | Recursive Aggregates as Intensional Functions. |
| bỏ sót bài mức 4–5 | CAV | 2022 | 4 | 0,347 | Distilling Constraints in Zero-Knowledge Protocols. |
| gợi ý nhầm bài mức 1 | ICLP | 2023 | 1 | 0,984 | Argument analysis using Answer Set Programming and Semantics-guided La |
| gợi ý nhầm bài mức 1 | ICLP | 2023 | 1 | 0,983 | Geometric reasoning on the Traveling Salesperson Problem: comparing An |
| gợi ý nhầm bài mức 1 | ICLP | 2024 | 1 | 0,973 | On Teaching Logic Programming in the Era of Generative AI. |
| gợi ý nhầm bài mức 1 | ICLP | 2023 | 1 | 0,964 | Explainable and Trustworthy Traffic Sign Detection for Safe Autonomous |
| gợi ý nhầm bài mức 1 | ICLP | 2022 | 1 | 0,963 | Epistemic Logic Programs: a Novel Perspective and Some Extensions. |
| gợi ý nhầm bài mức 1 | KR | 2024 | 1 | 0,962 | Explaining Decisions in ML Models: A Parameterized Complexity Analysis |

