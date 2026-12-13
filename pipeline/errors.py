"""Step 8a, error analysis and limits of the data, from the saved out-of-fold predictions (CPU, about a minute).

1. Ceiling: H when the true labels are known, and where the method loses (choosing papers or ordering them).
2. Errors by rating level, venue and year; calibration of P(rating > 1), which the length rule relies on.
3. Label consistency: papers of one publication group (same title or DOI) rated by the same person.
4. How much the 298-paper public half of Kaggle can tell two methods apart.
5. The most confident mistakes, for reading by hand.

  python pipeline/errors.py      # writes results/8_analysis/summary.md and results/8_analysis/mistakes.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import data
from decide import recommend
from model_constants import GAIN
from prepare import num, table

HERE = Path(__file__).resolve().parent


def h_parts(order, rows, y):
    w = 1 / np.log2(np.arange(len(order)) + 2)
    q = w @ ((y[order] - 1) / 4) / w.sum() if len(order) else 0.0
    r = (y[order] > 1).sum() / max((y[rows] > 1).sum(), 1)
    return (2 * q * r / (q + r) if q > 0 and r > 0 else 0.0), q, r


def best_length(order, rows, y):
    """Highest H over list lengths, for a fixed reading order."""
    return max(h_parts(order[:k], rows, y)[0] for k in range(1, len(order) + 1))


def load(d, keys):
    S, Q = np.load(d / 'specter2_oof.npz'), np.load(d / 'qwen_oof.npz')
    return {k: (S[k] + Q[k]) / 2 for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arrays', type=Path, default=HERE / 'frozen')
    ap.add_argument('--out', type=Path, default=HERE.parent / 'results/8_analysis')
    ap.add_argument('--sims', type=int, default=2000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, test = data.load()
    y, ids = train.Label.astype(int).to_numpy(), train.id.to_numpy(str)
    venue, year = train.venue.to_numpy(), train.year.astype(int).to_numpy()
    sp = np.load(HERE / 'frozen/splits.npz')
    splits = {k: sp[k] for k in sp.files}
    P = load(args.arrays, splits)
    md = ['# Bước 8a: phân tích lỗi và giới hạn của dữ liệu', '',
          'Mọi số dùng dự đoán ngoài mẫu của bốn cách chia theo nhóm công bố, trung bình trên 12 phần kiểm tra.', '']

    # 1. Ceiling and decomposition.
    rows_of = [(k, np.flatnonzero(f == i)) for k, f in splits.items() for i in range(3)]
    res = {n: [] for n in ('method', 'sel', 'ord', 'all', 'oracle')}
    for k, rows in rows_of:
        p = P[k]
        gain = p @ GAIN
        order = recommend(ids, rows, p)
        res['method'].append(h_parts(order, rows, y)[0])
        good = rows[y[rows] > 1]
        res['sel'].append(h_parts(good[np.lexsort((ids[good], -gain[good]))], rows, y)[0])
        res['ord'].append(h_parts(order[np.lexsort((ids[order], -y[order]))], rows, y)[0])
        res['all'].append(h_parts(good[np.lexsort((ids[good], -y[good]))], rows, y)[0])
        res['oracle'].append(best_length(rows[np.lexsort((ids[rows], -y[rows]))], rows, y))
    m = {n: float(np.mean(v)) for n, v in res.items()}
    md += ['## 1. Điểm trần và chỗ mất điểm', '',
           f"Chọn đúng mọi bài đáng đọc (giữ thứ tự của mô hình) nâng H từ {num(m['method'], 4)} lên {num(m['sel'], 4)}, "
           f"tức tăng {num(m['sel'] - m['method'], 3)}; xếp theo nhãn thật (giữ bài mô hình chọn) chỉ nâng lên "
           f"{num(m['ord'], 4)}, tức tăng {num(m['ord'] - m['method'], 3)}. Phần còn cải thiện được vì vậy nằm chủ yếu ở "
           'việc chọn bài đáng đọc. Hai phép thay này làm từng phần nên không tách được tác động riêng của từng khâu.', '',
           'Điểm trần là H khi biết đúng nhãn mọi bài và chọn độ dài tốt nhất. Nó nhỏ hơn 1 vì Q chỉ bằng 1 khi mọi bài '
           'trong danh sách đều mức 5. Hai dòng cuối bằng nhau vì chọn đúng mọi bài đáng đọc rồi xếp theo nhãn thật đã là '
           'danh sách tốt nhất có thể.', '',
           '| Danh sách | H |', '| --- | --- |',
           f"| Phương pháp | {num(m['method'], 4)} |",
           f"| Chọn đúng mọi bài đáng đọc, xếp theo mô hình | {num(m['sel'], 4)} |",
           f"| Mô hình chọn, xếp theo nhãn thật | {num(m['ord'], 4)} |",
           f"| Chọn đúng mọi bài đáng đọc, xếp theo nhãn thật | {num(m['all'], 4)} |",
           f"| Điểm trần (nhãn thật, độ dài tốt nhất) | {num(m['oracle'], 4)} |", '']

    # 2. Errors by level, venue, year; calibration.
    read_p = np.concatenate([1 - P[k][rows, 0] for k, rows in rows_of])
    yy = np.concatenate([y[rows] for _, rows in rows_of])
    chosen = np.concatenate([np.isin(rows, recommend(ids, rows, P[k])) for k, rows in rows_of])
    vv = np.concatenate([venue[rows] for _, rows in rows_of])
    yr = np.concatenate([year[rows] for _, rows in rows_of])
    lvl = pd.DataFrame({'nhãn': range(1, 6),
                        'số lần': [int((yy == v).sum()) for v in range(1, 6)],
                        'xác suất đáng đọc trung bình': [float(read_p[yy == v].mean()) for v in range(1, 6)],
                        'tỷ lệ được gợi ý': [float(chosen[yy == v].mean()) for v in range(1, 6)]})
    md += ['## 2. Lỗi theo mức nhãn, hội nghị, năm', '',
           f"Tỷ lệ được gợi ý tăng đều theo nhãn, từ {num(100 * lvl['tỷ lệ được gợi ý'].iloc[0], 1)}% ở nhãn 1 đến "
           f"{num(100 * lvl['tỷ lệ được gợi ý'].iloc[-1], 1)}% ở nhãn 5; các bài nhãn 1 được gợi ý là gợi ý nhầm. "
           'Mỗi bài xuất hiện một lần trong mỗi cách chia, nên mỗi bài được đếm bốn lần.', '',
           table(lvl)]
    by = []
    for name, key in (('hội nghị', vv), ('năm', np.where(yr <= 2018, '<=2018', np.where(yr <= 2022, '2019-2022', '>=2023')))):
        for v in sorted(set(key)):
            s = key == v
            by.append({'nhóm': f'{name} {v.upper() if name == "hội nghị" else v}', 'số lần': int(s.sum()),
                       'tỷ lệ đáng đọc': float((yy[s] > 1).mean()),
                       'AUC đọc hay bỏ': float(roc_auc_score(yy[s] > 1, read_p[s]))})
    by = pd.DataFrame(by)
    venue_auc = by[by.nhóm.str.startswith('hội nghị')]
    lo_v, hi_v = venue_auc.loc[venue_auc['AUC đọc hay bỏ'].idxmin()], venue_auc.loc[venue_auc['AUC đọc hay bỏ'].idxmax()]
    md += [f"AUC là xác suất một bài đáng đọc bất kỳ được mô hình chấm cao hơn một bài không đáng đọc bất kỳ (0,5 là đoán "
           f"ngẫu nhiên, 1 là phân biệt hoàn hảo). Giữa các hội nghị, AUC thấp nhất ở {lo_v.nhóm.split()[-1]} "
           f"({num(lo_v['AUC đọc hay bỏ'])}) và cao nhất ở {hi_v.nhóm.split()[-1]} ({num(hi_v['AUC đọc hay bỏ'])}); "
           'giữa các nhóm năm AUC gần nhau.', '', table(by)]
    bins = np.clip((read_p * 10).astype(int), 0, 9)
    cal = pd.DataFrame({'khoảng xác suất đáng đọc': [f'{num(b / 10, 1)}–{num((b + 1) / 10, 1)}' for b in range(10)],
                        'số lần': [int((bins == b).sum()) for b in range(10)],
                        'dự đoán trung bình': [float(read_p[bins == b].mean()) if (bins == b).any() else np.nan
                                               for b in range(10)],
                        'tỷ lệ đáng đọc thật': [float((yy[bins == b] > 1).mean()) if (bins == b).any() else np.nan
                                                for b in range(10)]})
    brier = float(np.mean((read_p - (yy > 1)) ** 2))
    md += ['Xác suất dự đoán khớp tỷ lệ thực tế ở hầu hết các khoảng (hiệu chỉnh tốt). Điều này cần thiết vì quy tắc '
           'chọn độ dài danh sách coi xác suất như thật. Điểm Brier (sai số bình phương trung bình của xác suất, càng '
           f'thấp càng tốt) là {num(brier, 4)}, so với {num(float(np.mean(((yy > 1).mean() - (yy > 1)) ** 2)), 4)} '
           'khi chỉ đoán theo tỷ lệ nền.', '', table(cal.dropna())]

    # 3. Label consistency inside publication groups.
    group = data.groups(train)
    pairs = [(i, j) for g in np.unique(group) for idx in [np.flatnonzero(group == g)] if len(idx) > 1
             for a, i in enumerate(idx) for j in idx[a + 1:]]
    same_read = np.mean([(y[i] > 1) == (y[j] > 1) for i, j in pairs])
    same_level = np.mean([y[i] == y[j] for i, j in pairs])
    rng = np.random.default_rng(0)
    rand = [(i, j) for i, j in rng.integers(0, len(y), (20000, 2)) if i != j and venue[i] == venue[j]]
    sizes = pd.Series(group).value_counts()
    big = sizes.index[0]
    in_big = [(i, j) for i, j in pairs if group[i] == big]
    rest = [(i, j) for i, j in pairs if group[i] != big]
    md += ['## 3. Độ nhất quán của nhãn', '',
           f'{len(pairs)} cặp bài cùng nhóm công bố (cùng tiêu đề hoặc DOI): {same_read:.0%} cùng đáng đọc hay không, '
           f'{same_level:.0%} cùng đúng một mức. Cặp ngẫu nhiên cùng hội nghị: '
           f'{np.mean([(y[i] > 1) == (y[j] > 1) for i, j in rand]):.0%} và {np.mean([y[i] == y[j] for i, j in rand]):.0%}. '
           f'{len(in_big)} trong {len(pairs)} cặp thuộc một nhóm {int(sizes.iloc[0])} bản ghi trang bìa kỷ yếu, '
           f'đều nhãn 1; trong {len(rest)} cặp còn lại, {np.mean([y[i] == y[j] for i, j in rest]):.0%} cùng đúng một '
           f'mức và {np.mean([(y[i] > 1) == (y[j] > 1) for i, j in rest]):.0%} cùng đáng đọc hay không.', '']

    # 4. What the public half can resolve.
    other = HERE / 'frozen/keywords_v60'
    md += ['## 4. Nửa công khai của Kaggle phân xử được đến đâu', '']
    if other.exists():
        P2 = load(other, splits)
        p1, p2 = P['production'], P2['production']
        h1, d = [], []
        for _ in range(args.sims):
            rows = rng.choice(len(y), len(test), replace=False)
            half = rng.permutation(rows)[:len(test) // 2]
            o1, o2 = recommend(ids, rows, p1), recommend(ids, rows, p2)
            a = h_parts(o1[np.isin(o1, half)], half, y)[0]
            b = h_parts(o2[np.isin(o2, half)], half, y)[0]
            h1.append(a)
            d.append(a - b)
        h1, d = np.array(h1), np.array(d)
        md += [f'Điểm công khai trên 298 bài dao động nhiều so với khoảng cách giữa hai phương án gần nhau: độ lệch '
               f'chuẩn của H trên nửa công khai là {num(h1.std(), 4)}. Hai phương án (từ khóa viết tay và luật '
               'kết hợp) có điểm công khai 0,66703 và 0,66114, chênh 0,00589, dù H đánh giá chéo của chúng gần bằng nhau; '
               f'trong mô phỏng, {np.mean(np.abs(d) >= 0.0059):.0%} số lần có chênh lệch cỡ đó theo một chiều bất kỳ.', '',
               f'Cách mô phỏng, lặp {args.sims} lần: lấy ngẫu nhiên 596 bài có nhãn từ tập huấn luyện làm tập kiểm tra giả, '
               'lập danh sách trên cả 596 bài, rồi chỉ chấm điểm một nửa 298 bài như Kaggle. Dùng dự đoán ngoài mẫu của '
               'hai phương án (luật kết hợp và từ khóa viết tay); mô phỏng không huấn luyện lại mô hình.', '',
               '| Đại lượng | Giá trị |', '| --- | --- |',
               f'| Độ lệch chuẩn của H trên nửa công khai | {num(h1.std(), 4)} |',
               f'| Độ lệch chuẩn của chênh lệch H giữa hai phương án | {num(d.std(), 4)} |',
               f'| Tỷ lệ mô phỏng có chênh lệch từ 0,0059 trở lên (theo một chiều bất kỳ) | {np.mean(np.abs(d) >= 0.0059):.0%} |',
               '']

    # 5. Most confident mistakes on the production split.
    p = P['production']
    rp = 1 - p[:, 0]
    frame = pd.DataFrame({'id': ids, 'venue': venue, 'year': year, 'label': y, 'P_read': rp,
                          'expected_gain': p @ GAIN, 'title': train.title})
    miss = frame[frame.label >= 4].nsmallest(15, 'P_read').assign(kind='bỏ sót bài mức 4–5')
    false = frame[frame.label == 1].nlargest(15, 'P_read').assign(kind='gợi ý nhầm bài mức 1')
    mistakes = pd.concat([miss, false])
    mistakes.to_csv(args.out / 'mistakes.csv', index=False)
    n_iclp = int((false.venue == 'iclp').sum())
    md += ['## 5. Lỗi tự tin nhất (cách chia chính)', '',
           f'Trong 15 bài nhãn 1 bị gợi ý nhầm với xác suất cao nhất, {n_iclp} bài thuộc ICLP, hội nghị có tỷ lệ '
           'đáng đọc cao (0,743), nên mô hình cho các bài này xác suất cao dù người chấm cho nhãn 1. Các bài nhãn 4–5 '
           f'bị bỏ sót thuộc {", ".join(sorted(set(miss.venue.str.upper())))}. Bảng nêu sáu bài mỗi loại; đủ 30 bài '
           'trong `mistakes.csv`.', '',
           table(mistakes.groupby('kind').head(6)[['kind', 'venue', 'year', 'label', 'P_read', 'title']]
                 .rename(columns={'kind': 'loại lỗi', 'venue': 'hội nghị', 'year': 'năm', 'label': 'nhãn',
                                  'P_read': 'xác suất đáng đọc', 'title': 'tiêu đề'})
                 .assign(**{'hội nghị': lambda f: f['hội nghị'].str.upper(),
                            'tiêu đề': lambda f: f['tiêu đề'].str.slice(0, 70)}))]
    (args.out / 'summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
