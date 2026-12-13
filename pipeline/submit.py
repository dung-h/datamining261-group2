"""Step 7: network outputs -> recommended list -> submission CSV (CPU, seconds).

  python pipeline/submit.py                                    # saved outputs -> results/7_submit/submission.csv
  python pipeline/submit.py --arrays pipeline/runs/NAME --out results/7_submit/retrained.csv --reference results/7_submit/submission.csv
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import data
from decide import recommend
from model_constants import GAIN

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arrays', type=Path, default=HERE / 'frozen')
    ap.add_argument('--out', type=Path, default=HERE.parent / 'results/7_submit/submission.csv')
    ap.add_argument('--reference', type=Path)
    args = ap.parse_args()
    _, test = data.load()
    ids = test.id.to_numpy(str)
    parts = []
    for name in ('specter2', 'qwen'):
        z = np.load(args.arrays / f'{name}_test.npz')
        assert np.array_equal(z['ids'].astype(str), ids)
        parts.append(z['probabilities'])
    p = np.mean(parts, axis=0)
    chosen = recommend(ids, np.arange(len(ids)), p)
    priority = np.zeros(len(ids))
    priority[chosen] = 1 + 9 * (p @ GAIN)[chosen]
    assert len(set(ids)) == 596 and np.isfinite(priority).all() and (priority >= 0).all()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text('id,priority\n' + ''.join(f'{i},{v:.17g}\n' for i, v in zip(ids, priority)))
    print(f'recommended={len(chosen)}  sha256={hashlib.sha256(args.out.read_bytes()).hexdigest()}  -> {args.out}')
    if args.reference:
        ref = pd.read_csv(args.reference, dtype={'id': str}).set_index('id').loc[ids].priority.to_numpy()
        both = (ref > 0) & (priority > 0)
        print(f'vs {args.reference.name}: papers entering/leaving {int(((priority > 0) & (ref == 0)).sum())}/{int(((priority == 0) & (ref > 0)).sum())}  '
              f'spearman {pd.Series(ref[both]).corr(pd.Series(priority[both]), method="spearman"):.4f}')


if __name__ == '__main__':
    main()
