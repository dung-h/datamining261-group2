# Bước 4: phân cụm và ngoại lai

Bước này nhóm các bài theo chủ đề để xem sở thích của người chấm có đi theo chủ đề hay không. Văn bản đưa vào là tiêu đề cộng tóm tắt của cả 3090 bài huấn luyện và kiểm tra, không dùng nhãn. Mỗi bài được biểu diễn bằng vectơ TF-IDF (đếm từ có trọng số) trên 6503 từ, rút xuống 100 chiều bằng SVD (phân rã giá trị suy biến), rồi gom bằng K-means. Kết quả chỉ để mô tả; mô hình dự đoán không dùng nhãn cụm.

## Chọn số cụm

Số cụm K được chọn theo hệ số tách cụm silhouette (từ −1 đến 1, càng cao càng tách rõ). Hệ số lớn nhất chỉ khoảng 0,06, nên các cụm tách nhau yếu và chỉ dùng để mô tả chủ đề.

| K | hệ số silhouette |
|---|---|
| 4 | 0,0319 |
| 5 | 0,0385 |
| 6 | 0,0416 |
| 7 | 0,0434 |
| 8 | 0,0483 |
| 9 | 0,0521 |
| 10 | 0,0540 |
| 11 | 0,0570 |
| 12 | 0,0565 |

K = 11 có hệ số cao nhất (0,0570) nên được chọn.

## Kết quả với 11 cụm

Tỷ lệ bài đáng đọc khác nhau rõ giữa các cụm, từ 0,024 ở cụm 8 (từ đặc trưng: conference, proceedings) đến 0,871 ở cụm 4 (asp, answer). "Độ hữu ích" là trung bình của (nhãn − 1) / 4.

| cụm | bài huấn luyện | bài kiểm tra | tỷ lệ đáng đọc | độ hữu ích | từ đặc trưng |
|---|---|---|---|---|---|
| 0 | 272 | 81 | 0,540 | 0,262 | type, theory, calculus, semantics, types, category |
| 1 | 273 | 47 | 0,846 | 0,583 | neural, learning, networks, knowledge, based, network |
| 2 | 260 | 58 | 0,758 | 0,429 | query, logic, ontology, knowledge, description, belief |
| 3 | 409 | 113 | 0,518 | 0,238 | verification, program, programs, smt, analysis, tool |
| 4 | 255 | 33 | 0,871 | 0,644 | asp, answer, set, programming, programs, solving |
| 5 | 304 | 91 | 0,562 | 0,242 | order, problem, finite, logic, complexity, decidable |
| 6 | 153 | 30 | 0,699 | 0,399 | agent, agents, planning, actions, action, multi |
| 7 | 323 | 101 | 0,563 | 0,268 | synthesis, algorithm, time, model, state, systems |
| 8 | 85 | 15 | 0,024 | 0,018 | conference, proceedings, international, july, cav, workshop |
| 9 | 108 | 15 | 0,769 | 0,398 | argumentation, frameworks, arguments, semantics, abstract, aba |
| 10 | 52 | 12 | 0,712 | 0,490 | vehicle, vehicles, traffic, driving, autonomous, vehicular |

Chỉ số Rand hiệu chỉnh (đo mức trùng giữa cụm và năm mức nhãn, 0 là ngẫu nhiên, 1 là trùng hẳn) trong tập huấn luyện là 0,034. Cụm theo chủ đề vì vậy không đoán được mức nhãn, dù tỷ lệ đáng đọc khác nhau.

## Ngoại lai

Ngoại lai là 1% số bài có điểm LOF (mức lệch so với láng giềng gần nhất) cao nhất: 31 bài. Trong số 25 bài huấn luyện của nhóm này, 15 bài nhãn 1; số bài theo nhãn 2, 3, 4, 5 lần lượt là 2, 3, 3, 2. 7 bài không có tóm tắt. Mười hai bài đứng đầu:

| tập | mã bài | tiêu đề | nhãn |
|---|---|---|---|
| huấn luyện | 1028 | Welcome to Mozilla. | 1 |
| huấn luyện | 454 | Front Matter, Table of Contents, Preface, List of Authors. | 1 |
| huấn luyện | 409 | Front Matter, Table of Contents, Preface, Conference Organization. | 1 |
| huấn luyện | 429 | Front Matter, Table of Contents, Preface, Conference Organization. | 1 |
| huấn luyện | 1590 | Front Matter, Table of Contents, Preface, Conference Organization. | 1 |
| huấn luyện | 1749 | Front Matter, Table of Contents, Preface, Conference Organization. | 1 |
| huấn luyện | 1840 | Front Matter, Table of Contents, Preface, Conference Organization. | 1 |
| huấn luyện | 1924 | Front Matter, Table of Contents, Preface, Conference Organization. | 1 |
| huấn luyện | 1941 | Platoon String Stability: A Passivity Perspective. | 2 |
| huấn luyện | 1942 | Collaborative Collision Avoidance for CAVs in Unpredictable Scenarios. | 4 |
| huấn luyện | 1030 | A Dinosaurs view on Blockchains. | 1 |
| kiểm tra | 2130 | Formal Verification of a Vehicle-to-Vehicle (V2V) Messaging System. | chưa biết |


## Dùng cho các bước sau
- Các cụm khác nhau rõ về tỷ lệ đáng đọc nhưng chỉ số Rand hiệu chỉnh với nhãn gần 0: chủ đề chỉ giải thích một phần sở thích. Mô hình dùng bộ mã hóa văn bản thay vì nhãn cụm.
- Ngoại lai chủ yếu là trang bìa kỷ yếu và bản ghi lạ; bước 8a kiểm mô hình xử lý chúng thế nào.
- Cụm xe tự hành xuất hiện do trùng chữ viết tắt CAV; giữ nguyên vì nhãn của chúng vẫn là đánh giá thật của người chấm.
