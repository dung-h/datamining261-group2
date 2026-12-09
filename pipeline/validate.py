"""Out-of-fold evaluation on four publication-group splits, with paired bootstrap intervals (CPU, a few minutes).

Every row is compared with the full method. The interval resamples publication groups with replacement (1000 times),
the same sample for all rows and all four splits, with predictions held fixed.

  python pipeline/validate.py [--arrays pipeline/frozen] [--reps 1000]
"""
import argparse
import json
import os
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
    q = w @ ((y[order] - 1) / 4) / w.sum()
    r = (y[order] > 1).sum() / (y[rows] > 1).sum()
    return 2 * q * r / (q + r), q, r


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
    args = ap.parse_args()
    train, _ = data.load()
    y = train.Label.astype(int).to_numpy()
    _, gidx = np.unique(data.groups(train), return_inverse=True)
    sp = np.load(HERE / 'frozen/splits.npz')
    splits = {k: sp[k] for k in sp.files}
    P = {n: dict(np.load(args.arrays / f'{n}_oof.npz')) for n in ('specter2', 'qwen')}
    P['tfidf'] = {k: tfidf(train, y, fold) for k, fold in splits.items()}
    G.update(y=y, ids=train.id.to_numpy(str), gidx=gidx, n_groups=gidx.max() + 1, splits=splits, P=P)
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
    (HERE / 'out').mkdir(exist_ok=True)
    (HERE / 'out/validation.json').write_text(json.dumps(dict(reps=args.reps, table=table), indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
