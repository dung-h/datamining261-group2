"""Raw competition data -> cleaned records, publication groups, group folds and simple per-paper columns."""
import csv
import html
import io
import json
import math
import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_ZIP = ROOT / 'data/assignment-data-mining-261.zip'
ABSTRACTS = ROOT / 'data/abstracts_collected.csv'


def clean(text):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', html.unescape(str(text or '')))).strip()


def parse_test(raw):
    """Test.csv in the archive is an RTF document wrapping the CSV text; decode it first."""
    text = raw.decode('latin1')
    marker = text.find('\\cf0 ')
    if marker < 0:
        return pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    text = text[marker + len('\\cf0 '):]
    text = re.sub(r'\\\r?\n', '\n', text)
    text = re.sub(r'\\u(-?\d+) ?(?:\?)?', lambda m: chr(int(m[1]) % 65536), text)
    text = text.replace('\\uc0', '')
    text = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes([int(m[1], 16)]).decode('cp1252'), text)
    text = text.replace('\\{', '{').replace('\\}', '}').replace('\\\\', '\\')
    text = '\n'.join(line[:-1] if line.endswith('\\') else line for line in text.splitlines())
    return pd.DataFrame(list(csv.DictReader(io.StringIO(text.rsplit('}', 1)[0])))).fillna('')


def load():
    """Return train and test frames (test in submission-template order) with raw_title, title and abstract."""
    with zipfile.ZipFile(DATA_ZIP) as z:
        train = pd.read_csv(z.open('train.csv'), dtype=str, keep_default_na=False)
        test = parse_test(z.read('Test.csv'))
        template = pd.read_csv(z.open('Submission.csv'), dtype=str, keep_default_na=False)
    assert len(train) == 2494 and len(test) == 596 and test.id.is_unique and set(test.id) == set(template.id)
    test = test.set_index('id').loc[template.id].reset_index()
    abstracts = pd.read_csv(ABSTRACTS, dtype=str, keep_default_na=False)
    out = []
    for name, frame in (('train', train), ('test', test)):
        meta = abstracts[abstracts['split'] == name].set_index('id')
        assert meta.index.is_unique and set(meta.index) == set(frame.id)
        frame = frame.copy()
        frame['raw_title'] = frame.title
        frame['title'] = frame.title.map(clean)
        # Abstracts flagged in identity review (source authors or version differ from the record) are not used.
        frame['abstract'] = [('' if meta.loc[i].identity_review_note.strip() else clean(meta.loc[i].abstract)) for i in frame.id]
        out.append(frame)
    return out[0], out[1]


def groups(train):
    """Records sharing a normalised title or a DOI / Semantic Scholar link form one publication group."""
    parent = list(range(len(train)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    titles = [re.sub(r'[^a-z0-9]+', ' ', unicodedata.normalize('NFKD', t).casefold()).strip() for t in train.title]
    links = [d.strip().casefold() for d in train.doi]
    links = [d if d.startswith('10.') or 'semanticscholar.org/paper/' in d else None for d in links]
    for keys in (titles, links):
        first = {}
        for i, key in enumerate(keys):
            if key is None:
                continue
            if key in first:
                parent[find(i)] = find(first[key])
            else:
                first[key] = i
    return np.array([find(i) for i in range(len(train))])


def group_folds(group, k=3, seed=20261031):
    """Greedy size-balanced split of publication groups into k folds."""
    rng = np.random.default_rng(seed)
    members = {}
    for i, g in enumerate(group):
        members.setdefault(g, []).append(i)
    keys = list(members)
    rng.shuffle(keys)
    keys.sort(key=lambda g: -len(members[g]))
    fold, size = np.full(len(group), -1), [0] * k
    for g in keys:
        j = min(range(k), key=lambda x: (size[x], x))
        fold[members[g]] = j
        size[j] += len(members[g])
    return fold


def features(frame):
    """Venue, year and, for title and abstract, availability and log word count."""
    rows = []
    for d in frame.to_dict('records'):
        row = {'venue': str(d.get('venue') or 'unknown').strip().lower(), 'year': float(d.get('year') or 0)}
        for field in ('title', 'abstract'):
            text = str(d.get(field) or '')
            row[f'{field}_available'] = int(bool(text.strip()))
            row[f'{field}_log_words'] = math.log1p(len(text.split()))
        rows.append(row)
    return pd.DataFrame(rows)
