# Bước 2: hiểu dữ liệu

## Phân bố nhãn

Bài đáng đọc (nhãn 2–5) chiếm 63,8%; nhãn 1 là nhãn phổ biến nhất (36,2%).

| nhãn | số bài | tỷ lệ |
|---|---|---|
| 1 | 903 | 0,362 |
| 2 | 514 | 0,206 |
| 3 | 438 | 0,176 |
| 4 | 367 | 0,147 |
| 5 | 272 | 0,109 |

## Theo hội nghị

Tỷ lệ đáng đọc của mỗi hội nghị là phần bài có nhãn 2–5; độ hữu ích là trung bình của (nhãn − 1) / 4.

| hội nghị | số bài | tỷ lệ đáng đọc | độ hữu ích | số bài kiểm tra |
|---|---|---|---|---|
| cav | 657 | 0,543 | 0,280 | 221 |
| iclp | 456 | 0,743 | 0,486 | 0 |
| kr | 661 | 0,732 | 0,432 | 151 |
| lics | 604 | 0,523 | 0,234 | 187 |
| lpnmr | 116 | 0,819 | 0,534 | 37 |

## Theo nhóm năm

| nhóm năm | số bài | tỷ lệ đáng đọc | độ hữu ích | số bài kiểm tra |
|---|---|---|---|---|
| 2019-2022 | 972 | 0,631 | 0,364 | 267 |
| <=2018 | 651 | 0,596 | 0,310 | 200 |
| >=2023 | 871 | 0,677 | 0,389 | 129 |

## Khối hội nghị × nhóm năm (số bài, tỷ lệ đáng đọc, độ hữu ích trung bình)

| hội nghị | nhóm năm | số bài | tỷ lệ đáng đọc | độ hữu ích |
|---|---|---|---|---|
| cav | 2019-2022 | 285 | 0,554 | 0,304 |
| cav | <=2018 | 174 | 0,477 | 0,236 |
| cav | >=2023 | 198 | 0,586 | 0,284 |
| iclp | 2019-2022 | 177 | 0,729 | 0,487 |
| iclp | <=2018 | 68 | 0,676 | 0,371 |
| iclp | >=2023 | 211 | 0,777 | 0,521 |
| kr | 2019-2022 | 222 | 0,685 | 0,421 |
| kr | <=2018 | 156 | 0,750 | 0,429 |
| kr | >=2023 | 283 | 0,760 | 0,443 |
| lics | 2019-2022 | 237 | 0,544 | 0,233 |
| lics | <=2018 | 213 | 0,535 | 0,238 |
| lics | >=2023 | 154 | 0,474 | 0,231 |
| lpnmr | 2019-2022 | 51 | 0,882 | 0,632 |
| lpnmr | <=2018 | 40 | 0,700 | 0,438 |
| lpnmr | >=2023 | 25 | 0,880 | 0,490 |

## Khác biệt giữa tập huấn luyện và tập kiểm tra

Tỷ lệ bài của từng hội nghị trong mỗi tập:

| hội nghị | huấn luyện | kiểm tra |
|---|---|---|
| cav | 0,263 | 0,371 |
| iclp | 0,183 | 0,000 |
| kr | 0,265 | 0,253 |
| lics | 0,242 | 0,314 |
| lpnmr | 0,047 | 0,062 |

Số từ trung bình của tiêu đề: 8,4 ở tập huấn luyện, 8,3 ở tập kiểm tra.

## Độ dài tiêu đề theo nhãn

Trung vị số từ của tiêu đề là 8 ở mọi nhãn và trung bình chỉ dao động từ 8,0 đến 8,9, nên độ dài tiêu đề không phân biệt được nhãn.

| nhãn | trung bình | trung vị |
|---|---|---|
| 1 | 8,9 | 8 |
| 2 | 8,0 | 8 |
| 3 | 8,0 | 8 |
| 4 | 8,0 | 8 |
| 5 | 8,6 | 8 |

## Tác giả xuất hiện nhiều nhất

| tác giả | số bài | tỷ lệ đáng đọc | độ hữu ích |
|---|---|---|---|
| Bernd Finkbeiner | 24 | 0,833 | 0,365 |
| Francesca Toni | 19 | 0,789 | 0,447 |
| Giuseppe De Giacomo | 17 | 0,529 | 0,265 |
| Clark Barrett | 17 | 0,588 | 0,294 |
| Markus Hecher | 16 | 0,812 | 0,578 |
| Torsten Schaub | 16 | 0,875 | 0,578 |
| Krishnendu Chatterjee | 16 | 0,625 | 0,297 |
| Pedro Cabalar | 15 | 0,733 | 0,517 |
| Francesco Ricca | 15 | 0,933 | 0,683 |
| Carsten Lutz | 15 | 0,933 | 0,600 |
| Tran Cao Son | 14 | 0,857 | 0,661 |
| Jesse Heyninck | 13 | 0,769 | 0,423 |
| Jorge Fandinno | 13 | 0,692 | 0,481 |
| Markus Ulbricht | 13 | 0,692 | 0,385 |
| Meghyn Bienvenu | 13 | 0,846 | 0,558 |

43% bài kiểm tra có ít nhất một tác giả xuất hiện từ ba lần trở lên trong tập huấn luyện, nên tác giả là thông tin lặp lại giữa hai tập.


## Dùng cho các bước sau
- Tỷ lệ đáng đọc khác nhau rõ theo hội nghị và năm, nên hai thông tin này là cột phụ của mô hình.
- Tập kiểm tra lệch về hội nghị so với tập huấn luyện, nên bước 6 báo H theo từng hội nghị.
- Tác giả lặp lại nhiều giữa tập huấn luyện và tập kiểm tra; tác giả là một loại mục trong luật kết hợp ở bước 3.
