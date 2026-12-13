"""Step 3, pattern mining: class association rules over paper items, and the six rule features the model uses (CPU).

Each paper is a transaction. Its items are title words, adjacent title word pairs, abstract words, the venue, a year
band and the authors. A rule X -> c has an itemset X of one or two items and a class c:
  read (label > 1), skip (label 1) or high (label >= 4).
Frequent itemsets are found Apriori-style: single items with support >= MIN_SUPPORT papers, then pairs of frequent items
(two abstract words are never paired). A rule is kept when the lower Wilson bound (99%) of its confidence exceeds the
base rate of c, so a rule seen on few papers needs a high confidence; a pair must beat both single-item parents by
PAIR_GAIN. Rules are mined on training rows only; see rule_features for the cross-fitting of training rows.

  python pipeline/patterns.py              # mine on all labelled papers, write results/3_patterns/
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import data

HERE = Path(__file__).resolve().parent
MIN_SUPPORT = 10
Z = 2.576
PAIR_GAIN = 0.05
CLASSES = ('read', 'skip', 'high')
WORD = re.compile(r'[a-z][a-z0-9]*(?:-[a-z0-9]+)*')


def targets(y):
    y = np.asarray(y)
    return np.c_[y > 1, y == 1, y >= 4].astype(np.float64)


def words(text):
    return [w for w in WORD.findall(str(text).lower()) if len(w) > 2 and w not in ENGLISH_STOP_WORDS]


def year_band(year):
    try:
        y = int(float(year))
    except ValueError:
        return 'unknown'
    return '<=2018' if y <= 2018 else '2019-2022' if y <= 2022 else '>=2023'


def items(frame):
    """One set of items per paper."""
    out = []
    for d in frame.to_dict('records'):
        t = words(d['title'])
        s = {f'title:{w}' for w in t} | {f'title:{a} {b}' for a, b in zip(t, t[1:])}
        s |= {f'abstract:{w}' for w in words(d['abstract'])}
        s.add('venue:' + str(d['venue']).strip().lower())
        s.add('year:' + year_band(d['year']))
        s |= {'author:' + a.strip().casefold() for a in str(d['authors']).split(',') if a.strip()}
        out.append(s)
    return out


def incidence(item_sets, vocab):
    index = {v: j for j, v in enumerate(vocab)}
    rows, cols = [], []
    for i, s in enumerate(item_sets):
        js = [index[v] for v in s if v in index]
        rows += [i] * len(js)
        cols += js
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(item_sets), len(vocab)))


def wilson_low(k, n, z=Z):
    p = k / n
    centre = p + z * z / (2 * n)
    spread = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - spread) / (1 + z * z / n)


def mine(item_sets, y):
    """Return the kept rules as a DataFrame: items (tuple), cls, support, hits, confidence, lift, low_lift."""
    T = targets(y)
    prior = T.mean(0)
    counts = pd.Series([v for s in item_sets for v in s]).value_counts()
    vocab = sorted(counts.index[counts >= MIN_SUPPORT])
    X = incidence(item_sets, vocab)
    support = np.asarray(X.sum(0)).ravel()
    hits = np.asarray((X.T @ T))                                   # items x classes
    single_conf = hits / support[:, None]
    rules = []
    for c in range(len(CLASSES)):
        low = wilson_low(hits[:, c], support)
        for j in np.flatnonzero(low > prior[c]):
            rules.append(((vocab[j],), c, support[j], hits[j, c], single_conf[j, c], low[j] / prior[c]))
    # Pairs: every frequent item with every frequent non-abstract item.
    other = np.array([not v.startswith('abstract:') for v in vocab])
    Xo = X[:, other]
    oidx = np.flatnonzero(other)
    both = (Xo.T @ X).tocoo()                                      # non-abstract item x any item
    keep = (both.data >= MIN_SUPPORT) & (oidx[both.row] != both.col)
    # A pair of two non-abstract items appears twice; keep it once.
    keep &= ~(other[both.col] & (oidx[both.row] > both.col))
    r, b, n = both.row[keep], both.col[keep], both.data[keep]
    a = oidx[r]
    for c in range(len(CLASSES)):
        joint = sparse.csr_matrix(Xo.multiply(T[:, [c]])).T @ X  # papers of class c containing both items
        k = np.asarray(joint.tocsr()[r, b]).ravel()
        conf = k / n
        low = wilson_low(k, n)
        ok = (low > prior[c]) & (conf >= np.maximum(single_conf[a, c], single_conf[b, c]) + PAIR_GAIN)
        for i in np.flatnonzero(ok):
            rules.append(((vocab[a[i]], vocab[b[i]]), c, n[i], k[i], conf[i], low[i] / prior[c]))
    out = pd.DataFrame(rules, columns=['items', 'cls', 'support', 'hits', 'confidence', 'low_lift'])
    return out.astype({'support': int, 'hits': int})


def score(rules, item_sets):
    """Six features per paper: for each class, log of the largest low_lift among matching rules and log(1 + matches)."""
    out = np.zeros((len(item_sets), 2 * len(CLASSES)))
    if not len(rules):
        return out
    vocab = sorted({v for its in rules['items'] for v in its})
    X = incidence(item_sets, vocab)
    index = {v: j for j, v in enumerate(vocab)}
    R = sparse.csr_matrix((np.ones(sum(len(i) for i in rules['items'])),
                           ([index[v] for its in rules['items'] for v in its],
                            [r for r, its in enumerate(rules['items']) for _ in its])),
                          shape=(len(vocab), len(rules)))
    size = np.array([len(i) for i in rules['items']])
    match = (X @ R).toarray() == size[None, :]                    # papers x rules
    for c in range(len(CLASSES)):
        cols = np.flatnonzero(rules['cls'].to_numpy() == c)
        m = match[:, cols]
        lift = np.log(rules['low_lift'].to_numpy()[cols])
        out[:, 2 * c] = np.where(m, lift[None, :], 0).max(1, initial=0)
        out[:, 2 * c + 1] = np.log1p(m.sum(1))
    return out


def rule_features(fit_items, fit_y, fit_groups, query_items, inner=3):
    """Features for the training rows (cross-fitted over `inner` group folds) and for the query rows (rules from all)."""
    fit_y = np.asarray(fit_y)
    fit = np.zeros((len(fit_items), 2 * len(CLASSES)))
    f = data.group_folds(np.asarray(fit_groups), k=inner)
    for k in range(inner):
        tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
        fit[te] = score(mine([fit_items[i] for i in tr], fit_y[tr]), [fit_items[i] for i in te])
    return fit, score(mine(fit_items, fit_y), query_items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE.parent / 'results/3_patterns')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, test = data.load()
    y = train.Label.astype(int).to_numpy()
    its, test_its = items(train), items(test)
    rules = mine(its, y)
    key = lambda r: list(zip(r['items'], r['cls']))
    # Stability: which rules are found again on each training part of the production split.
    fold = data.group_folds(data.groups(train))
    again = [set(key(mine([its[i] for i in np.flatnonzero(fold != f)], y[fold != f]))) for f in range(3)]
    rules['stable'] = [all(k in a for a in again) for k in key(rules)]
    feats = score(rules, test_its)
    rules['cls'] = [CLASSES[c] for c in rules['cls']]
    rules['rule'] = [' & '.join(i) for i in rules['items']]
    rules = rules.sort_values(['cls', 'low_lift'], ascending=[True, False])
    rules.drop(columns='items').to_csv(args.out / 'rules.csv', index=False)

    from prepare import num, table
    counts = pd.Series([v.split(':')[0] for s in its for v in s]).value_counts()
    frequent = pd.Series([v for s in its for v in s]).value_counts()
    frequent = pd.Series([v.split(':')[0] for v in frequent.index[frequent >= MIN_SUPPORT]]).value_counts()
    lop = {'read': 'đáng đọc (nhãn 2–5)', 'skip': 'bỏ qua (nhãn 1)', 'high': 'rất đáng đọc (nhãn 4–5)'}
    loai = {'abstract': 'từ trong tóm tắt', 'title': 'từ hoặc cặp từ trong tiêu đề', 'author': 'tác giả',
            'venue': 'hội nghị', 'year': 'nhóm năm'}
    md = ['# Bước 3: khai phá mẫu và luật kết hợp\n',
          f'Bước này tìm các luật dạng "mục → lớp", ví dụ "tiêu đề có answer set → đáng đọc". Mỗi bài là một giao dịch '
          f'gồm các mục: từ trong tiêu đề và tóm tắt, cặp từ liền nhau trong tiêu đề, hội nghị, nhóm năm và tác giả. '
          f'Tiền tố trong tên mục cho biết nguồn: `title:` (tiêu đề), `abstract:` (tóm tắt), `author:` (tác giả), `venue:` (hội nghị), `year:` (nhóm năm). Một luật có một hoặc hai mục và dự đoán một trong ba lớp: {", ".join(lop.values())}.\n',
          f'Một mục được xét khi xuất hiện ở ít nhất {MIN_SUPPORT} bài. Một luật được giữ khi cận dưới của khoảng tin cậy '
          f'Wilson 99% của độ tin cậy (tỷ lệ bài có mục đó thuộc lớp) vẫn cao hơn tỷ lệ nền của lớp trong tập huấn '
          f'luyện; nhờ vậy luật dựa trên ít bài phải có độ tin cậy rất cao. Luật hai mục phải hơn cả hai luật một mục '
          f'thành phần ít nhất {num(PAIR_GAIN, 2)}.\n',
          '## Mục và mục phổ biến\n',
          table(pd.DataFrame({'loại mục': [loai[c] for c in counts.index], 'số lần xuất hiện': counts.to_numpy(),
                              'số mục khác nhau xuất hiện từ 10 bài': frequent.reindex(counts.index).fillna(0).astype(int).to_numpy()})),
          '## Số luật theo lớp\n']
    summary = rules.groupby('cls').agg(luật=('rule', 'size'), ổn_định=('stable', 'mean')).round(3).reset_index()
    summary['bài_test_khớp'] = [round(float((feats[:, 2 * CLASSES.index(c) + 1] > 0).mean()), 3) for c in summary.cls]
    lo, hi = summary.ổn_định.min(), summary.ổn_định.max()
    md.append(f'Chỉ {num(100 * lo, 0)}–{num(100 * hi, 0)}% số luật được tìm lại trên cả ba phần huấn luyện của cách chia chính, '
              'nên mô hình không dùng luật tìm trên toàn bộ dữ liệu cho bài huấn luyện mà khai phá lại trên từng phần '
              'huấn luyện (xem cuối tệp). Phần lớn bài kiểm tra khớp ít nhất một luật.\n')
    md.append(table(pd.DataFrame({'lớp': [lop[c] for c in summary.cls], 'số luật': summary.luật,
                                  'tỷ lệ luật ổn định': summary.ổn_định,
                                  'tỷ lệ bài kiểm tra khớp luật': summary.bài_test_khớp})))
    md.append('Luật ổn định là luật được tìm lại trên cả ba phần huấn luyện. Bài kiểm tra khớp luật khi chứa mọi mục của '
              'ít nhất một luật của lớp tương ứng.\n')
    for c in CLASSES:
        md.append(f'## Mười luật mạnh nhất: {lop[c]}\n')
        md.append('Các cột: số bài chứa mục của luật; số bài trong đó thuộc lớp; độ tin cậy; độ nâng thận trọng '
                  '(cận dưới Wilson của độ tin cậy chia cho tỷ lệ nền, càng lớn càng mạnh); luật có ổn định hay không.\n')
        top = rules[rules.cls == c].head(10)
        md.append(table(top[['rule', 'support', 'hits', 'confidence', 'low_lift', 'stable']].round(3).rename(
            columns={'rule': 'luật (mục & mục)', 'support': 'số bài chứa', 'hits': 'số bài đúng lớp',
                     'confidence': 'độ tin cậy', 'low_lift': 'độ nâng thận trọng', 'stable': 'ổn định'}).replace(
            {True: 'có', False: 'không'})))
    md += [
        '',
        '## Dùng cho các bước sau',
        '- Sáu đặc trưng luật là cột phụ của mô hình. Luật được khai phá lại trên từng phần huấn luyện; bài '
        'huấn luyện nhận đặc trưng tính chéo qua 3 phần, không từ luật tìm trên nhãn của chính nó.',
        '- Bước 6 so sánh với danh sách từ khóa viết tay: H tương đương trong sai số đo. Luật được khai phá tự động từ '
        'dữ liệu huấn luyện bằng một thủ tục cố định, nên không phụ thuộc lựa chọn tay của người làm.',
        '- Luật bỏ qua mạnh nhất là các từ của bản ghi kỷ yếu (proceedings, conference, tháng hội nghị), khớp'
        ' với phát hiện ở bước 1.',
        '',
    ]
    (args.out / 'summary.md').write_text('\n'.join(md))
    print((args.out / 'summary.md').read_text())


if __name__ == '__main__':
    main()
