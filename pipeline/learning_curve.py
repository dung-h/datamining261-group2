"""Step 8b, limits: learning curve of the method itself (GPU, about 50 minutes on one 16 GB card).

For every fold of the four publication-group splits, the method is trained on 25%, 50%, 75% and 100% of the training
publication groups (a fixed random subset per fold), with the training length of model.SETTINGS and both seeds, and the
held-out fold is scored. Rules are mined on the subset only. Labels of the held-out fold are never used for fitting.

  python pipeline/learning_curve.py [--out pipeline/runs/curve]
Writes the out-of-fold arrays per share to --out and results/8_analysis/learning_curve.{md,json}.
"""
import argparse
import re
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import data
import model
import patterns
from decide import recommend

HERE = Path(__file__).resolve().parent
SHARES = (0.25, 0.5, 0.75, 1.0)
G = {}


def h_of(order, rows):
    y = G['y']
    w = 1 / np.log2(np.arange(len(order)) + 2)
    q = w @ ((y[order] - 1) / 4) / w.sum()
    r = (y[order] > 1).sum() / (y[rows] > 1).sum()
    return 2 * q * r / (q + r) if q > 0 and r > 0 else 0.0


def replicate(seed):
    n = len(G['y'])
    mult = np.ones(n, int) if seed is None else \
        np.random.default_rng(seed).multinomial(G['n_groups'], np.full(G['n_groups'], 1 / G['n_groups']))[G['gidx']]
    out = {}
    for share, P in G['P'].items():
        hs = []
        for key, fold in G['splits'].items():
            for f in range(3):
                rows = np.repeat(np.flatnonzero(fold == f), mult[fold == f])
                hs.append(h_of(recommend(G['ids'], rows, P[key]), rows))
        out[share] = float(np.mean(hs))
    return out


def fit_all(args, train, y, titles, items, base, group, splits):
    start = time.time()
    for name in model.ENCODERS:
        s = model.SETTINGS[name]
        for share in SHARES:
            path = args.out / f'{share:.2f}_{name}_oof.npz'
            if path.exists():
                continue
            oof = {key: np.zeros((len(y), 5)) for key in splits}
            for key, fold in splits.items():
                for f in range(3):
                    ref, rows = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                    groups = np.unique(group[ref])
                    keep = np.random.default_rng(20261031 + f).permutation(groups)[:round(share * len(groups))]
                    ref = ref[np.isin(group[ref], keep)]
                    side, q_side = model.side_inputs(items, base, y, group, ref, [items[i] for i in rows], base[rows])
                    query = [([titles[i] for i in rows], q_side)]
                    oof[key][rows] = np.mean([model.fit(name, titles, side, y, ref, seed, query, s['epochs'], s['clip'])[0]
                                              for seed in model.SEEDS], 0)
                    print(f'[{time.time() - start:6.0f}s] {name} share {share} {key} {f} ({len(ref)} papers)', flush=True)
            np.savez_compressed(path, **oof)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE / 'runs/curve')
    ap.add_argument('--reps', type=int, default=1000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, _ = data.load()
    y, titles = train.Label.astype(int).to_numpy(), train.title.tolist()
    group = data.groups(train)
    sp = np.load(HERE / 'frozen/splits.npz')
    splits = {k: sp[k] for k in sp.files}
    fit_all(args, train, y, titles, patterns.items(train), model.base_inputs(train), group, splits)

    _, gidx = np.unique(group, return_inverse=True)
    P = {share: {k: np.mean([np.load(args.out / f'{share:.2f}_{n}_oof.npz')[k] for n in model.ENCODERS], 0)
                 for k in splits} for share in SHARES}
    G.update(y=y, ids=train.id.to_numpy(str), gidx=gidx, n_groups=gidx.max() + 1, splits=splits, P=P)
    point = replicate(None)
    with Pool() as pool:
        reps = pool.map(replicate, range(1, args.reps + 1), chunksize=8)
    n_train = {share: int(round(share * len(y) * 2 / 3)) for share in SHARES}
    table = {}
    for share in SHARES:
        d = np.array([r[share] - r[1.0] for r in reps])
        table[share] = dict(H=point[share], papers=n_train[share], dH=point[share] - point[1.0],
                            lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
    res = HERE.parent / 'results/8_analysis'
    res.mkdir(parents=True, exist_ok=True)
    (res / 'learning_curve.json').write_text(json.dumps({str(k): v for k, v in table.items()}, indent=1) + '\n')
    from scipy.optimize import curve_fit
    law = lambda n, a, b, c: a - b * n ** (-c)
    n = np.array([n_train[s] for s in SHARES], float)
    h = np.array([point[s] for s in SHARES])
    fit3 = curve_fit(law, n[:3], h[:3], p0=[.66, 5, .7], maxfev=20000)[0]
    fit4 = curve_fit(law, n, h, p0=[.66, 5, .7], maxfev=20000)[0]
    comma = lambda text: re.sub(r'(?<=\d)\.(?=\d)', ',', text)
    t75 = table[SHARES[2]]
    lines = ['# Bước 8b: đường học của phương pháp', '',
             comma(f"H tăng từ {h[0]:.4f} khi dùng {SHARES[0]:.0%} dữ liệu huấn luyện lên {h[3]:.4f} khi dùng toàn bộ, "
                   f"nhưng tăng chậm dần: từ 75% lên 100% chỉ thêm {-t75['dH']:.4f} "
                   f"(khoảng tin cậy 95%: {-t75['hi']:.4f} đến {-t75['lo']:.4f}). Khớp đường lũy thừa cho thấy gấp đôi số bài "
                   f"của mức 100% chỉ đưa H lên khoảng {law(2 * n[3], *fit4):.4f}."), '',
             'Mỗi lần thử giữ nguyên phần kiểm tra của cách chia và chỉ lấy một tỷ lệ các nhóm bài công bố làm dữ liệu huấn '
             'luyện (cùng một tập con cho mọi lần thử), huấn luyện lại cả hai bộ mã hóa với hai seed và khai phá lại luật '
             'trên tập con đó. Số vòng học lấy cố định theo `model.SETTINGS` ở mọi tỷ lệ, nên điểm ở 100% '
             f"({comma(f'{h[3]:.4f}')}) hơi thấp hơn điểm đánh giá chéo ở bước 6, nơi số vòng học được chọn riêng cho từng "
             f'phần. Khoảng tin cậy 95% của chênh lệch so với 100% lấy mẫu lại theo nhóm bài {args.reps} lần.', '',
             '| Tỷ lệ dữ liệu huấn luyện | Số bài huấn luyện (xấp xỉ) | H | Chênh lệch so với 100% [khoảng tin cậy 95%] |',
             '| --- | --- | --- | --- |']
    for share, t in table.items():
        band = '' if share == 1.0 else comma(f"{t['dH']:+.4f} [{t['lo']:+.4f}; {t['hi']:+.4f}]")
        lines.append(comma(f"| {share:.0%} | {t['papers']} | {t['H']:.4f} | {band} |"))
    lines += ['', 'Đường lũy thừa H = a − b·n^(−c), với n là số bài huấn luyện, được khớp qua bốn điểm trên. Để kiểm tra, khớp '
              'chỉ ba điểm đầu rồi dự đoán điểm 100%: kết quả '
              f'{comma(f"{law(n[3], *fit3):.4f}")} so với {comma(f"{h[3]:.4f}")} đo được. Mỗi lần đo '
              'huấn luyện trên hai phần ba số bài có nhãn (khoảng 1663 bài ở mức 100%); mô hình nộp huấn luyện trên cả '
              '2494 bài, ứng với dòng đầu của bảng dưới.', '',
              '| Số bài huấn luyện | H dự đoán |', '| --- | --- |']
    for m in (len(y), 2 * n[3], 4 * n[3]):
        lines.append(comma(f'| {int(m)} | {law(m, *fit4):.4f} |'))
    lines.append(comma(f'| tiệm cận (số bài rất lớn) | {fit4[0]:.4f} |'))
    table['power_law'] = dict(a=fit4[0], b=fit4[1], c=fit4[2], check_last_point=law(n[3], *fit3))
    (res / 'learning_curve.json').write_text(json.dumps({str(k): v for k, v in table.items()}, indent=1) + '\n')
    (res / 'learning_curve.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
