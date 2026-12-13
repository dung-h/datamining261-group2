# Bước 3: khai phá mẫu và luật kết hợp

Bước này tìm các luật dạng "mục → lớp", ví dụ "tiêu đề có answer set → đáng đọc". Mỗi bài là một giao dịch gồm các mục: từ trong tiêu đề và tóm tắt, cặp từ liền nhau trong tiêu đề, hội nghị, nhóm năm và tác giả. Tiền tố trong tên mục cho biết nguồn: `title:` (tiêu đề), `abstract:` (tóm tắt), `author:` (tác giả), `venue:` (hội nghị), `year:` (nhóm năm). Một luật có một hoặc hai mục và dự đoán một trong ba lớp: đáng đọc (nhãn 2–5), bỏ qua (nhãn 1), rất đáng đọc (nhãn 4–5).

Một mục được xét khi xuất hiện ở ít nhất 10 bài. Một luật được giữ khi cận dưới của khoảng tin cậy Wilson 99% của độ tin cậy (tỷ lệ bài có mục đó thuộc lớp) vẫn cao hơn tỷ lệ nền của lớp trong tập huấn luyện; nhờ vậy luật dựa trên ít bài phải có độ tin cậy rất cao. Luật hai mục phải hơn cả hai luật một mục thành phần ít nhất 0,05.

## Mục và mục phổ biến

| loại mục | số lần xuất hiện | số mục khác nhau xuất hiện từ 10 bài |
|---|---|---|
| từ trong tóm tắt | 147188 | 2574 |
| từ hoặc cặp từ trong tiêu đề | 27924 | 345 |
| tác giả | 6753 | 31 |
| hội nghị | 2494 | 5 |
| nhóm năm | 2494 | 3 |

## Số luật theo lớp

Chỉ 11–18% số luật được tìm lại trên cả ba phần huấn luyện của cách chia chính, nên mô hình không dùng luật tìm trên toàn bộ dữ liệu cho bài huấn luyện mà khai phá lại trên từng phần huấn luyện (xem cuối tệp). Phần lớn bài kiểm tra khớp ít nhất một luật.

| lớp | số luật | tỷ lệ luật ổn định | tỷ lệ bài kiểm tra khớp luật |
|---|---|---|---|
| rất đáng đọc (nhãn 4–5) | 1268 | 0,159 | 0,966 |
| đáng đọc (nhãn 2–5) | 569 | 0,176 | 0,955 |
| bỏ qua (nhãn 1) | 294 | 0,109 | 0,804 |

Luật ổn định là luật được tìm lại trên cả ba phần huấn luyện. Bài kiểm tra khớp luật khi chứa mọi mục của ít nhất một luật của lớp tương ứng.

## Mười luật mạnh nhất: đáng đọc (nhãn 2–5)

Các cột: số bài chứa mục của luật; số bài trong đó thuộc lớp; độ tin cậy; độ nâng thận trọng (cận dưới Wilson của độ tin cậy chia cho tỷ lệ nền, càng lớn càng mạnh); luật có ổn định hay không.

| luật (mục & mục) | số bài chứa | số bài đúng lớp | độ tin cậy | độ nâng thận trọng | ổn định |
|---|---|---|---|---|---|
| title:programming & abstract:answer | 91 | 89 | 0,978 | 1,404 | có |
| title:answer set | 119 | 115 | 0,966 | 1,401 | có |
| title:answer | 130 | 125 | 0,962 | 1,397 | có |
| title:programming & abstract:set | 91 | 88 | 0,967 | 1,378 | có |
| title:programming & abstract:asp | 63 | 62 | 0,984 | 1,376 | có |
| title:set | 125 | 119 | 0,952 | 1,373 | có |
| title:set programming | 86 | 83 | 0,965 | 1,368 | có |
| title:asp | 78 | 75 | 0,962 | 1,349 | có |
| title:programming & abstract:programming | 138 | 127 | 0,920 | 1,317 | có |
| title:logic & venue:kr | 60 | 57 | 0,950 | 1,290 | có |

## Mười luật mạnh nhất: bỏ qua (nhãn 1)

Các cột: số bài chứa mục của luật; số bài trong đó thuộc lớp; độ tin cậy; độ nâng thận trọng (cận dưới Wilson của độ tin cậy chia cho tỷ lệ nền, càng lớn càng mạnh); luật có ổn định hay không.

| luật (mục & mục) | số bài chứa | số bài đúng lớp | độ tin cậy | độ nâng thận trọng | ổn định |
|---|---|---|---|---|---|
| title:conference | 58 | 58 | 1,000 | 2,478 | có |
| title:proceedings | 56 | 56 | 1,000 | 2,469 | có |
| title:international conference | 49 | 49 | 1,000 | 2,432 | có |
| title:international | 57 | 56 | 0,982 | 2,393 | có |
| title:july | 39 | 39 | 1,000 | 2,360 | có |
| title:cav | 26 | 26 | 1,000 | 2,200 | có |
| title:workshop | 22 | 22 | 1,000 | 2,122 | có |
| title:conference logic | 19 | 19 | 1,000 | 2,047 | có |
| title:july proceedings | 18 | 18 | 1,000 | 2,018 | có |
| title:proceedings international | 18 | 18 | 1,000 | 2,018 | có |

## Mười luật mạnh nhất: rất đáng đọc (nhãn 4–5)

Các cột: số bài chứa mục của luật; số bài trong đó thuộc lớp; độ tin cậy; độ nâng thận trọng (cận dưới Wilson của độ tin cậy chia cho tỷ lệ nền, càng lớn càng mạnh); luật có ổn định hay không.

| luật (mục & mục) | số bài chứa | số bài đúng lớp | độ tin cậy | độ nâng thận trọng | ổn định |
|---|---|---|---|---|---|
| title:answer & abstract:asp | 78 | 68 | 0,872 | 2,906 | có |
| title:set & abstract:asp | 76 | 66 | 0,868 | 2,883 | có |
| title:answer set & abstract:asp | 75 | 65 | 0,867 | 2,871 | không |
| title:set programming & abstract:different | 18 | 18 | 1,000 | 2,852 | không |
| title:answer & abstract:declarative | 17 | 17 | 1,000 | 2,807 | có |
| title:answer & abstract:programs | 35 | 32 | 0,914 | 2,804 | có |
| title:answer & year:2019-2022 | 55 | 48 | 0,873 | 2,795 | có |
| title:set & abstract:programming | 105 | 87 | 0,829 | 2,791 | có |
| title:programming & abstract:answer | 91 | 76 | 0,835 | 2,783 | có |
| title:programming & abstract:asp | 63 | 54 | 0,857 | 2,771 | có |


## Dùng cho các bước sau
- Sáu đặc trưng luật là cột phụ của mô hình. Luật được khai phá lại trên từng phần huấn luyện; bài huấn luyện nhận đặc trưng tính chéo qua 3 phần, không từ luật tìm trên nhãn của chính nó.
- Bước 6 so sánh với danh sách từ khóa viết tay: H tương đương trong sai số đo. Luật được khai phá tự động từ dữ liệu huấn luyện bằng một thủ tục cố định, nên không phụ thuộc lựa chọn tay của người làm.
- Luật bỏ qua mạnh nhất là các từ của bản ghi kỷ yếu (proceedings, conference, tháng hội nghị), khớp với phát hiện ở bước 1.
