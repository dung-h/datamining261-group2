# Dữ liệu

Đặt tệp `assignment-data-mining-261.zip` tải từ trang cuộc thi Kaggle *Assignment Data Mining - 261* vào thư mục này.
Tệp gồm `train.csv` (2.494 bài có nhãn 1–5), `Test.csv` (596 bài) và `Submission.csv` (mẫu nộp). `Test.csv` là CSV bọc
trong RTF; `pipeline/data.py` giải mã nó và giải mã thực thể HTML trong tiêu đề.

`abstracts_collected.csv` chứa tóm tắt thu thập thêm cho 3.010 trên 3.090 bài (97,4%). Nguồn: Semantic Scholar
(1.866), OpenAIRE (619, gồm 166 trích từ PDF), OpenAlex (243), Crossref (100), kỷ yếu AAAI/KR, GI Krypto-Tag, Springer
và một số trang của tác giả hoặc cơ sở. Mỗi dòng ghi nguồn (`abstract_source`), đường dẫn (`abstract_url`), độ khớp
tiêu đề và ghi chú rà soát định danh (`identity_review_note`). Mỗi tóm tắt được đối chiếu với tiêu đề, hội nghị, năm,
DOI và tác giả của bài. Dòng có ghi chú rà soát định danh thuộc về một bản ghi khác, nên `data.py` để trống tóm tắt của
dòng đó.
