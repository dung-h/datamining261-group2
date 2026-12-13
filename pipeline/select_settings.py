"""Step 5a, classification: choose training length and gradient clipping by nested validation, and produce the method's out-of-fold predictions
(GPU, about 2 hours on one 16 GB card).

Grid: 1-6 passes over the data, clipping at norm 1 or none. Inside every training part, one third of the publication
groups is held out; the cell with the best mean log-likelihood there (average of the two seeds) is chosen, ties going to
fewer passes and then to clipping. The outer fold is scored with that cell and is never used for choosing. The same
choice made on all 2,494 papers gives the settings for the test papers (model.SETTINGS).

  python pipeline/select_settings.py --out pipeline/runs/NAME
Writes {specter2,qwen}_oof.npz (four splits), {specter2,qwen}_test.npz and settings.json, the format of frozen/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import data
import model
import patterns

HERE = Path(__file__).resolve().parent
PASSES = 6
CLIPS = {'clip1': 1.0, 'noclip': None}


def nll(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y - 1], 1e-9, None))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, test = data.load()
    titles, y = train.title.tolist(), train.Label.astype(int).to_numpy()
    items, test_items = patterns.items(train), patterns.items(test)
    base, base_test = model.base_inputs(train), model.base_inputs(test)
    group = data.groups(train)
    splits = np.load(HERE / 'frozen/splits.npz')          # publication-group folds; 'production' = data.group_folds
    assert np.array_equal(splits['production'], data.group_folds(group))
    jobs = [(key, f) for key in splits.files for f in range(3)] + [('test', -1)]
    choices, start = {}, time.time()
    for name in model.ENCODERS:
        oof = {key: np.zeros((len(y), 5)) for key in splits.files}
        for key, f in jobs:
            cache = args.out / f'grid_{key}_{f}_{name}.npz'
            if key == 'test':
                ref, rows = np.arange(len(y)), np.arange(len(test))
                q_titles, q_items, q_base = test.title.tolist(), test_items, base_test
            else:
                ref, rows = np.flatnonzero(splits[key] != f), np.flatnonzero(splits[key] == f)
                q_titles, q_items, q_base = [titles[i] for i in rows], [items[i] for i in rows], base[rows]
            inner_fold = data.group_folds(group[ref])
            itrain, ival = ref[inner_fold != 0], ref[inner_fold == 0]
            # Rules are mined afresh on each training scope: ref for the outer fit, itrain for the inner one.
            side, q_side = model.side_inputs(items, base, y, group, ref, q_items, q_base)
            side_in, ival_side = model.side_inputs(items, base, y, group, itrain, [items[i] for i in ival], base[ival])
            outer = (q_titles, q_side)
            if not cache.exists():
                res = {}
                for tag, clip in CLIPS.items():
                    for seed in model.SEEDS:
                        h = model.fit(name, titles, side_in, y, itrain, seed, [([titles[i] for i in ival], ival_side)],
                                      PASSES, clip, every_epoch=True)
                        res[f'inner_{tag}_{seed}'] = np.stack([e[0] for e in h]).astype(np.float32)
                        h = model.fit(name, titles, side, y, ref, seed, [outer], PASSES, clip, every_epoch=True)
                        res[f'outer_{tag}_{seed}'] = np.stack([e[0] for e in h]).astype(np.float32)
                        print(f'[{time.time() - start:6.0f}s] {name} {key} {f} {tag} {seed}', flush=True)
                np.savez_compressed(cache, **res)
            z = np.load(cache)
            inner = {(t, e): nll(np.mean([z[f'inner_{t}_{s}'][e] for s in model.SEEDS], 0), y[ival])
                     for t in CLIPS for e in range(PASSES)}
            t, e = min(inner, key=lambda c: (round(inner[c], 6), c[1], list(CLIPS).index(c[0])))
            choices[f'{name} {key} {f}'] = dict(epochs=e + 1, clip=CLIPS[t], inner_nll=inner[(t, e)])
            p = np.mean([z[f'outer_{t}_{s}'][e].astype(np.float64) for s in model.SEEDS], 0)
            if key == 'test':
                np.savez_compressed(args.out / f'{name}_test.npz', ids=test.id.to_numpy(str), probabilities=p)
            else:
                oof[key][rows] = p
        np.savez_compressed(args.out / f'{name}_oof.npz', **oof)
    (args.out / 'settings.json').write_text(json.dumps(choices, indent=1) + '\n')
    for name in model.ENCODERS:
        c = choices[f'{name} test -1']
        print(f"{name}: chosen on all papers epochs={c['epochs']} clip={c['clip']}  (model.SETTINGS: {model.SETTINGS[name]})")


if __name__ == '__main__':
    main()
