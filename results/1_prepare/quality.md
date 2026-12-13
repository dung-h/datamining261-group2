# Bước 1: chuẩn bị dữ liệu

## Đọc dữ liệu thô

`train.csv` có 2494 bài có nhãn. `Test.csv` có 596 bài, lưu dưới dạng CSV bọc trong RTF (định dạng văn bản có kiểu chữ); hàm `data.parse_test` bóc lớp RTF, giải mã ký tự Unicode và sắp bài theo thứ tự của `Submission.csv`.

## Tổng quan dữ liệu thô

Dữ liệu cuộc thi chỉ có bảy cột (mã bài, tiêu đề, hội nghị, năm, tác giả, DOI và nhãn), không có tóm tắt: toàn bộ tóm tắt phải thu thập từ nguồn ngoài. Bảng dưới liệt kê những điểm bất thường về chất lượng; mỗi điểm được xử lý ở bước ghi bên phải.

| Điểm bất thường | Số lượng | Xử lý |
|---|---|---|
| Không có cột tóm tắt | 3090 bài | thu thập tóm tắt từ nguồn công khai (xem dưới) |
| Tác giả để trống | 233 bài | đặt mục tác giả rỗng; không loại bài |
| Cột DOI là liên kết Semantic Scholar, không phải DOI thật | 1273 bài (41%) | dùng liên kết này chỉ để phát hiện bài trùng |
| Tiêu đề chứa thực thể HTML (ví dụ `&amp;`, `&apos;`) | 57 bài | giải mã thành ký tự thường |
| Tiêu đề có ký tự ngoài ASCII (chữ có dấu, ký hiệu toán) | 71 bài | giữ nguyên; bộ mã hóa xử lý được |
| Tiêu đề rất ngắn (tối đa 3 từ) | 108 bài | phần lớn là bản ghi kỷ yếu, trang bìa hoặc sự kiện; giữ nguyên |
| Bài có năm 2026 | 1 bài | giữ nguyên; nhóm năm gộp mọi năm từ 2023 |
| Tiêu đề trùng hoặc DOI trùng trong tập huấn luyện | 14 bài trùng tiêu đề, 8 bài trùng DOI thật | gộp thành nhóm (mục "Bản ghi trùng") |

## Giá trị thiếu

Chỉ cột tác giả có giá trị thiếu: 192 trong 2494 bài huấn luyện (7,7%); 41 trong 596 bài kiểm tra (6,9%).

| tập | cột | thiếu | tổng |
|---|---|---|---|
| huấn luyện | tiêu đề | 0 | 2494 |
| huấn luyện | hội nghị | 0 | 2494 |
| huấn luyện | năm | 0 | 2494 |
| huấn luyện | tác giả | 192 | 2494 |
| huấn luyện | DOI | 0 | 2494 |
| kiểm tra | tiêu đề | 0 | 596 |
| kiểm tra | hội nghị | 0 | 596 |
| kiểm tra | năm | 0 | 596 |
| kiểm tra | tác giả | 41 | 596 |
| kiểm tra | DOI | 0 | 596 |

## Làm sạch tiêu đề

Làm sạch gồm: giải mã thực thể HTML (ví dụ `&amp;`) ở 57 tiêu đề.

## Tích hợp tóm tắt từ nguồn ngoài

Thu thập thêm tóm tắt từ các cơ sở dữ liệu công khai: 3010 trên 3090 bài tìm được. Tám nguồn lớn nhất, tính theo số bài:

| nguồn | số bài |
|---|---|
| Semantic Scholar | 1866 |
| OpenAIRE | 453 |
| OpenAlex | 243 |
| OpenAIRE-linked | 166 |
| Crossref | 100 |
| AAAI | 67 |
| GI | 42 |
| Springer | 33 |

35 tóm tắt có ghi chú rà soát định danh: nguồn khớp tiêu đề và năm nhưng danh sách tác giả hoặc phiên bản khác bản ghi của đề bài. Để an toàn, các tóm tắt này không được dùng.

Số bài có tóm tắt sau khi loại các bản bị nghi nhầm định danh:

| tập | có tóm tắt | tổng |
|---|---|---|
| huấn luyện | 2397 | 2494 |
| kiểm tra | 578 | 596 |

Trong tập huấn luyện, 71 bản ghi là kỷ yếu, tuyển tập hoặc sự kiện; 0 bản ghi trong số đó được chấm trên mức 1. Số bài theo loại bản ghi (suy ra khi thu thập tóm tắt) và nhãn:

| loại bản ghi | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| bài báo hoặc đóng góp ngắn | 832 | 514 | 438 | 367 | 272 |
| kỷ yếu hoặc tuyển tập | 63 | 0 | 0 | 0 | 0 |
| sự kiện hoặc chương trình | 8 | 0 | 0 | 0 | 0 |

## Bản ghi trùng

Bài trùng tiêu đề sau chuẩn hóa, hoặc trùng DOI hay liên kết Semantic Scholar, được gộp thành một nhóm: 2479 nhóm, trong đó 11 nhóm có từ 2 bài (26 bài). Nhãn trong nhóm giống nhau ở 7/11 nhóm. Khi đánh giá, cả nhóm luôn nằm cùng một phần.

## Bản gần trùng

Hai tiêu đề là bản gần trùng khi độ tương tự cosin giữa hai vectơ TF-IDF (đếm từ có trọng số) từ 0,9 trở lên.

Trong tập huấn luyện có 7 cặp gần trùng nằm ở hai nhóm khác nhau, nên có thể rơi vào hai phần chia khác nhau; 100% số cặp cùng nhãn.

Giữa tập huấn luyện và tập kiểm tra có 5 cặp, liên quan 5 bài kiểm tra.

| tiêu đề 1 | nhãn 1 | tiêu đề 2 | nhãn 2 |
|---|---|---|---|
| Computer Aided Verification - 35th International Conference, CAV 20... | 1 | Computer Aided Verification - 35th International Conference, CAV 20... | 1 |
| Computer Aided Verification - 35th International Conference, CAV 20... | 1 | Computer Aided Verification - 35th International Conference, CAV 20... | 1 |
| Computer Aided Verification - 35th International Conference, CAV 20... | 1 | Computer Aided Verification - 35th International Conference, CAV 20... | 1 |
| Computer Aided Verification - 33rd International Conference, CAV 20... | 1 | Computer Aided Verification - 33rd International Conference, CAV 20... | 1 |
| Computer Aided Verification - 32nd International Conference, CAV 20... | 1 | Computer Aided Verification - 32nd International Conference, CAV 20... | 1 |
| Computer Aided Verification - 30th International Conference, CAV 20... | 1 | Computer Aided Verification - 30th International Conference, CAV 20... | 1 |
| Computer Aided Verification - 28th International Conference, CAV 20... | 1 | Computer Aided Verification - 28th International Conference, CAV 20... | 1 |


## Dùng cho các bước sau
- `data.load()` áp đúng cách làm sạch này cho mọi bước.
- Nhóm công bố (bài trùng tiêu đề hoặc DOI) quyết định cách chia dữ liệu: bài cùng nhóm luôn nằm cùng một phần, để bài trùng không có mặt ở cả phần huấn luyện lẫn phần kiểm tra.
- Tóm tắt có ghi chú rà soát định danh bị bỏ; việc có tóm tắt và độ dài tóm tắt là cột phụ của mô hình.
- Bản ghi kỷ yếu và sự kiện không bị loại bằng tay; bước 3 kiểm luật kết hợp có tự tìm ra chúng không.
