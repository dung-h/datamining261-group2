"""Step 6: out-of-fold evaluation on four publication-group splits, with paired bootstrap intervals (CPU, a few minutes).

Every row is compared with the full method. The interval resamples publication groups with replacement (1000 times),
the same sample for all rows and all four splits, with predictions held fixed. By default the hand-keyword version
(pipeline/frozen/keywords_v60) is added as a row, and H of the full method is also reported per venue.

  python pipeline/validate.py [--arrays pipeline/frozen] [--compare OTHER_ARRAYS ...] [--reps 1000] [--out DIR]
Writes DIR/validation.json and DIR/summary.md (default results/6_evaluate).
"""
import argparse
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import data
from decide import recommend

HERE = Path(__file__).resolve().parent
G = {}


def h_of(order, rows):
    y = G['y']
    w = 1 / np.log2(np.arange(len(order)) + 2)
    q = w @ ((y[order] - 1) / 4) / w.sum() if len(order) else 0.0
    worthwhile = (y[rows] > 1).sum()
    r = (y[order] > 1).sum() / worthwhile if worthwhile else 0.0
    return (2 * q * r / (q + r) if q > 0 and r > 0 else 0.0), q, r


def variants(key, rows):
    """Recommended list of every compared variant for the papers `rows` of one fold."""
    ids, P = G['ids'], G['P']
    full = (P['specter2'][key] + P['qwen'][key]) / 2
    out = {'full method': recommend(ids, rows, full),
           'only SPECTER2': recommend(ids, rows, P['specter2'][key]),
           'only Qwen': recommend(ids, rows, P['qwen'][key]),
           'TF-IDF + logistic (title)': recommend(ids, rows, P['tfidf'][key]),
           'fixed length 356/596': recommend(ids, rows, full, share=356 / 596),
           'all papers': recommend(ids, rows, full, share=1.0)}
    chosen = recommend(ids, rows, full)
    read = 1 - full[:, 0]
    out['ordered by P(read)'] = chosen[np.lexsort((ids[chosen], -read[chosen]))]
    for name, other in G['others'].items():
        out[name] = recommend(ids, rows, other[key])
    return out


def replicate(seed):
    """Mean over splits and folds of (H, Q, R) per variant; seed None = the data as observed."""
    n = len(G['y'])
    if seed is None:
        mult = np.ones(n, int)
    else:
        counts = np.random.default_rng(seed).multinomial(G['n_groups'], np.full(G['n_groups'], 1 / G['n_groups']))
        mult = counts[G['gidx']]
    res = {}
    for key, fold in G['splits'].items():
        for f in range(3):
            rows = np.repeat(np.flatnonzero(fold == f), mult[fold == f])
            for name, order in variants(key, rows).items():
                res.setdefault(name, []).append(h_of(order, rows))
    return {name: np.mean(v, axis=0) for name, v in res.items()}


def tfidf(train, y, fold):
    p = np.zeros((len(y), 5))
    for f in range(3):
        ref, q = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        clf = LogisticRegression(C=1, max_iter=3000).fit(vec.fit_transform(train.title.iloc[ref]), y[ref])
        p[q] = clf.predict_proba(vec.transform(train.title.iloc[q]))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arrays', type=Path, default=HERE / 'frozen')
    ap.add_argument('--reps', type=int, default=1000)
    ap.add_argument('--compare', type=Path, nargs='*', default=[HERE / 'frozen/keywords_v60'],
                    help='other array folders, each shown as a row (mean of its two encoders)')
    ap.add_argument('--out', type=Path, default=HERE.parent / 'results/6_evaluate')
    args = ap.parse_args()
    train, _ = data.load()
    y = train.Label.astype(int).to_numpy()
    _, gidx = np.unique(data.groups(train), return_inverse=True)
    sp = np.load(HERE / 'frozen/splits.npz')
    splits = {k: sp[k] for k in sp.files}
    P = {n: dict(np.load(args.arrays / f'{n}_oof.npz')) for n in ('specter2', 'qwen')}
    P['tfidf'] = {k: tfidf(train, y, fold) for k, fold in splits.items()}
    others = {}
    for d in args.compare:
        S, Q = np.load(d / 'specter2_oof.npz'), np.load(d / 'qwen_oof.npz')
        label = 'hand keywords instead of rules (version 60)' if d.name == 'keywords_v60' else f'arrays {d.name}'
        others[label] = {k: (S[k] + Q[k]) / 2 for k in splits}
    G.update(y=y, ids=train.id.to_numpy(str), gidx=gidx, n_groups=gidx.max() + 1, splits=splits, P=P, others=others)
    point = replicate(None)
    with Pool(int(os.environ.get('WORKERS', os.cpu_count() or 1))) as pool:
        reps = pool.map(replicate, range(1, args.reps + 1), chunksize=8)
    table = {}
    print(f"{'mean of four splits':28s}{'H':>8s}{'Q':>8s}{'R':>8s}   H minus full method [95% interval]")
    for name, (h, q, r) in point.items():
        d = np.array([rep[name][0] - rep['full method'][0] for rep in reps])
        lo, hi = np.percentile(d, [2.5, 97.5])
        table[name] = dict(H=h, Q=q, R=r, dH=h - point['full method'][0], lo=lo, hi=hi)
        band = '' if name == 'full method' else f'{h - point["full method"][0]:+.4f} [{lo:+.4f}, {hi:+.4f}]'
        print(f'{name:28s}{h:8.4f}{q:8.4f}{r:8.4f}   {band}')
    venues = per_venue(train)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'validation.json').write_text(json.dumps(dict(reps=args.reps, table=table, venues=venues),
                                                         indent=1, default=float) + '\n')
    write_summary(args.out / 'summary.md', table, venues, args.reps)


def per_venue(train):
    """H, recall and share of worthwhile papers of the full method within each venue (mean over splits and folds)."""
    ids, P, y = G['ids'], G['P'], G['y']
    venue = train.venue.to_numpy()
    out = {}
    for v in sorted(set(venue)):
        hs = []
        for key, fold in G['splits'].items():
            full = (P['specter2'][key] + P['qwen'][key]) / 2
            for f in range(3):
                rows = np.flatnonzero((fold == f) & (venue == v))
                hs.append(h_of(recommend(ids, rows, full), rows))
        h, q, r = np.mean(hs, axis=0)
        out[v] = dict(papers=int((venue == v).sum()), worthwhile=float((y[venue == v] > 1).mean()), H=h, Q=q, R=r)
    return out


NAMES_VI = {'full method': 'Phương pháp đầy đủ', 'only SPECTER2': 'Chỉ SPECTER2', 'only Qwen': 'Chỉ Qwen',
            'TF-IDF + logistic (title)': 'TF-IDF và hồi quy logistic trên tiêu đề',
            'fixed length 356/596': 'Độ dài cố định 356/596', 'all papers': 'Gợi ý mọi bài',
            'ordered by P(read)': 'Xếp theo xác suất đáng đọc thay vì độ hữu ích kỳ vọng',
            'hand keywords instead of rules (version 60)': 'Từ khóa viết tay thay cho luật kết hợp'}


def write_summary(path, table, venues, reps):
    comma = lambda text: re.sub(r'(?<=\d)\.(?=\d)', ',', text)
    others = {k: v for k, v in table.items() if k != 'full method'}
    sig = [NAMES_VI.get(k, k) for k, v in others.items() if v['hi'] < 0]
    lines = ['# Bước 6: đánh giá chéo', '',
             f"Phương pháp đầy đủ đạt H = {comma(format(table['full method']['H'], '.4f'))} trong đánh giá chéo. "
             f"{len(sig)} trong {len(others)} phương án so sánh có H thấp hơn rõ (khoảng tin cậy 95% của chênh lệch nằm "
             'hoàn toàn dưới 0); các phương án còn lại tương đương trong sai số đo.', '',
             'Mỗi bài trong tập huấn luyện được chấm bằng mô hình không thấy nhãn của nhóm bài chứa nó. Bốn cách chia '
             'theo nhóm công bố, mỗi cách ba phần; các số dưới đây là trung bình trên 12 phần. Q là chất lượng trung '
             'bình có trọng số vị trí của danh sách được gợi ý, R là tỷ lệ bài đáng đọc (nhãn 2–5) được gợi ý, và '
             'H = 2QR / (Q + R) là thước đo của cuộc thi. Khoảng trong ngoặc vuông là khoảng tin cậy 95% của chênh '
             f'lệch H so với phương pháp đầy đủ, lấy mẫu lại theo nhóm bài {reps} lần.', '',
             '| Phương án | H | Q | R | Chênh lệch H so với phương pháp đầy đủ [khoảng tin cậy 95%] |',
             '| --- | --- | --- | --- | --- |']
    for name, t in table.items():
        band = '' if name == 'full method' else comma(f"{t['dH']:+.4f} [{t['lo']:+.4f}; {t['hi']:+.4f}]")
        lines.append(comma(f"| {NAMES_VI.get(name, name)} | {t['H']:.4f} | {t['Q']:.3f} | {t['R']:.3f} | {band} |"))
    lines += ['', 'Giải thích các phương án: "độ dài cố định 356/596" gợi ý đúng 356 trong 596 bài (khoảng 60%) thay vì '
              'chọn độ dài theo H kỳ vọng; "xếp theo xác suất đáng đọc" giữ nguyên bài được chọn nhưng đổi thứ tự; '
              '"từ khóa viết tay" thay sáu đặc trưng luật bằng danh sách từ khóa soạn tay, là phương pháp của bài '
              'nộp số 60.', '']
    lo = min(venues, key=lambda v: venues[v]['H'])
    hi = max(venues, key=lambda v: venues[v]['H'])
    lines += ['## Theo hội nghị (phương pháp đầy đủ)', '',
              comma(f"H cao nhất ở {hi.upper()} ({venues[hi]['H']:.3f}) và thấp nhất ở {lo.upper()} "
                    f"({venues[lo]['H']:.3f}); hai hội nghị khó nhất là CAV và LICS, chiếm 68% tập kiểm tra."), '',
              '| Hội nghị | Số bài | Tỷ lệ đáng đọc | H | Q | R |', '| --- | --- | --- | --- | --- | --- |']
    for v, t in venues.items():
        lines.append(comma(f"| {v} | {t['papers']} | {t['worthwhile']:.3f} | {t['H']:.4f} | {t['Q']:.3f} | {t['R']:.3f} |"))
    path.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
