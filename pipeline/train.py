"""Step 5b, classification: train both encoders on all 2,494 labelled papers with the chosen settings and predict the test papers (GPU, minutes).

  python pipeline/train.py --out pipeline/runs/NAME
Writes {specter2,qwen}_test.npz, the format of frozen/ read by submit.py.
"""
import argparse
import time
from pathlib import Path

import numpy as np

import data
import model
import patterns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    train, test = data.load()
    titles, y = train.title.tolist(), train.Label.astype(int).to_numpy()
    group, everything = data.groups(train), np.arange(len(y))
    side, side_test = model.side_inputs(patterns.items(train), model.base_inputs(train), y, group, everything,
                                        patterns.items(test), model.base_inputs(test))
    query = [(test.title.tolist(), side_test)]
    start = time.time()
    for name in model.ENCODERS:
        s = model.SETTINGS[name]
        p = np.mean([model.fit(name, titles, side, y, everything, seed, query, s['epochs'], s['clip'])[0]
                     for seed in model.SEEDS], axis=0)
        np.savez_compressed(args.out / f'{name}_test.npz', ids=test.id.to_numpy(str), probabilities=p)
        print(f'[{time.time() - start:6.0f}s] {name} {s}', flush=True)


if __name__ == '__main__':
    main()
