"""Step 1, data preparation: decode, clean, integrate abstracts, find duplicates and near-duplicates (CPU, seconds).

  python pipeline/prepare.py      # writes results/1_prepare/papers.csv and results/1_prepare/quality.md
The model reads the same cleaning through data.load(); this step records what the cleaning did and how good the data is.
"""
import argparse
import html
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import data

HERE = Path(__file__).resolve().parent
NEAR = 0.9


def num(value, digits=3):
    """Number with a decimal comma, as in the Vietnamese report."""
    return f'{value:.{digits}f}'.replace('.', ',')


def table(frame):
    """Markdown table without extra dependencies; floats get three decimals and a decimal comma."""
    cols = [str(c) for c in frame.columns]
    fmt = lambda v: num(v) if isinstance(v, float) else str(v)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in frame.itertuples(index=False)]
    return '\n'.join(lines) + '\n'


def near_pairs(a_titles, b_titles=None):
    """Pairs of titles with TF-IDF cosine >= NEAR (word 1-2 grams); within one list when b_titles is None."""
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(list(a_titles) + list(b_titles or []))
    A = vec.transform(a_titles)
    B = A if b_titles is None else vec.transform(b_titles)
    S = (A @ B.T).tocoo()
    keep = S.data >= NEAR
    i, j, s = S.row[keep], S.col[keep], S.data[keep]
    if b_titles is None:
        keep = i < j
        i, j, s = i[keep], j[keep], s[keep]
    return i, j, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE.parent / 'results/1_prepare')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(data.DATA_ZIP) as z:
        raw_test = z.read('Test.csv')
    train, test = data.load()
    meta = pd.read_csv(data.ABSTRACTS, dtype=str, keep_default_na=False)
    y = train.Label.astype(int).to_numpy()
    group = data.groups(train)
    md = ['# Bước 1: chuẩn bị dữ liệu\n']

    md.append('## Đọc dữ liệu thô\n')
    rtf = raw_test.lstrip().startswith(b'{\\rtf')
    md.append(f'`train.csv` có {len(train)} bài có nhãn. `Test.csv` có {len(test)} bài'
              f'{", lưu dưới dạng CSV bọc trong RTF (định dạng văn bản có kiểu chữ)" if rtf else ""}; '
              'hàm `data.parse_test` bóc lớp RTF, giải mã ký tự Unicode và sắp bài theo thứ tự của `Submission.csv`.\n')

    md.append('## Tổng quan dữ liệu thô\n')
    md.append('Dữ liệu cuộc thi chỉ có bảy cột (mã bài, tiêu đề, hội nghị, năm, tác giả, DOI và nhãn), không có tóm tắt: '
              'toàn bộ tóm tắt phải thu thập từ nguồn ngoài. Bảng dưới liệt kê những điểm bất thường về chất lượng; '
              'mỗi điểm được xử lý ở bước ghi bên phải.\n')
    both_raw = pd.concat([train.assign(tap='huấn luyện'), test.assign(tap='kiểm tra')])
    link = both_raw.doi.str.startswith('http')
    nonascii = both_raw.raw_title.map(lambda t: any(ord(c) > 127 for c in t))
    short = both_raw.title.str.split().str.len() <= 3
    rows = [
        ('Không có cột tóm tắt', f'{len(both_raw)} bài', 'thu thập tóm tắt từ nguồn công khai (xem dưới)'),
        ('Tác giả để trống', f"{int((both_raw.authors.str.strip() == '').sum())} bài", 'đặt mục tác giả rỗng; không loại bài'),
        ('Cột DOI là liên kết Semantic Scholar, không phải DOI thật', f'{int(link.sum())} bài ({link.mean():.0%})'.replace('.', ','),
         'dùng liên kết này chỉ để phát hiện bài trùng'),
        ('Tiêu đề chứa thực thể HTML (ví dụ `&amp;`, `&apos;`)', f"{int(both_raw.raw_title.map(lambda t: html.unescape(t) != t).sum())} bài", 'giải mã thành ký tự thường'),
        ('Tiêu đề có ký tự ngoài ASCII (chữ có dấu, ký hiệu toán)', f'{int(nonascii.sum())} bài', 'giữ nguyên; bộ mã hóa xử lý được'),
        ('Tiêu đề rất ngắn (tối đa 3 từ)', f'{int(short.sum())} bài', 'phần lớn là bản ghi kỷ yếu, trang bìa hoặc sự kiện; giữ nguyên'),
        ('Bài có năm 2026', f"{int((both_raw.year.astype(str) == '2026').sum())} bài", 'giữ nguyên; nhóm năm gộp mọi năm từ 2023'),
        ('Tiêu đề trùng hoặc DOI trùng trong tập huấn luyện', f"{int(train.title.str.lower().duplicated(keep=False).sum())} bài trùng tiêu đề, {int((train.doi.duplicated(keep=False) & train.doi.str.startswith('10.')).sum())} bài trùng DOI thật", 'gộp thành nhóm (mục "Bản ghi trùng")'),
    ]
    md.append(table(pd.DataFrame(rows, columns=['Điểm bất thường', 'Số lượng', 'Xử lý'])))

    md.append('## Giá trị thiếu\n')
    rows = []
    for name, f in (('huấn luyện', train), ('kiểm tra', test)):
        for col, vi in (('title', 'tiêu đề'), ('venue', 'hội nghị'), ('year', 'năm'), ('authors', 'tác giả'),
                        ('doi', 'DOI')):
            rows.append(dict(tập=name, cột=vi, thiếu=int((f[col].str.strip() == '').sum()), tổng=len(f)))
    frame = pd.DataFrame(rows)
    missing = frame[frame.thiếu > 0]
    md.append('Chỉ cột tác giả có giá trị thiếu: ' + '; '.join(
        f'{r.thiếu} trong {r.tổng} bài {r.tập} ({r.thiếu / r.tổng:.1%})'.replace('.', ',')
        for r in missing.itertuples()) + '.\n')
    md.append(table(frame))

    md.append('## Làm sạch tiêu đề\n')
    both = pd.concat([train, test])
    ent = both.raw_title.map(lambda t: html.unescape(t) != t).sum()
    tag = both.raw_title.str.contains(r'<[^>]+>', regex=True).sum()
    space = both.raw_title.map(lambda t: re.sub(r'\s+', ' ', t).strip() != t).sum()
    todo = [f'giải mã thực thể HTML (ví dụ `&amp;`) ở {n} tiêu đề' for n in (ent,) if n]
    todo += [f'bỏ thẻ HTML ở {n} tiêu đề' for n in (tag,) if n]
    todo += [f'chuẩn hóa khoảng trắng ở {n} tiêu đề' for n in (space,) if n]
    md.append(('Làm sạch gồm: ' + '; '.join(todo) + '.\n') if todo else 'Tiêu đề không cần làm sạch.\n')

    md.append('## Tích hợp tóm tắt từ nguồn ngoài\n')
    src = meta[meta.abstract.str.strip() != ''].abstract_source.str.split(r'[ (:]', regex=True).str[0]
    src = src.replace({'Semantic': 'Semantic Scholar'})
    md.append(f'Thu thập thêm tóm tắt từ các cơ sở dữ liệu công khai: {(meta.abstract.str.strip() != "").sum()} trên '
              f'{len(meta)} bài tìm được. Tám nguồn lớn nhất, tính theo số bài:\n')
    md.append(table(src.value_counts().head(8).rename_axis('nguồn').reset_index(name='số bài')))
    flagged = meta.identity_review_note.str.strip() != ''
    md.append(f'{flagged.sum()} tóm tắt có ghi chú rà soát định danh: nguồn khớp tiêu đề và năm nhưng danh sách tác giả '
              'hoặc phiên bản khác bản ghi của đề bài. Để an toàn, các tóm tắt này không được dùng.\n')
    md.append('Số bài có tóm tắt sau khi loại các bản bị nghi nhầm định danh:\n')
    cov = pd.DataFrame([{'tập': n, 'có tóm tắt': int((f.abstract != '').sum()), 'tổng': len(f)}
                        for n, f in (('huấn luyện', train), ('kiểm tra', test))])
    md.append(table(cov))
    rec = meta[meta.split == 'train'].set_index('id').loc[train.id].record_type_candidate.to_numpy()
    kinds = {'event_or_program_record_candidate': 'sự kiện hoặc chương trình',
             'paper_or_short_contribution_candidate': 'bài báo hoặc đóng góp ngắn',
             'proceedings_or_collection_candidate': 'kỷ yếu hoặc tuyển tập'}
    rec = pd.Series(rec).map(kinds).fillna(pd.Series(rec)).to_numpy()
    non_paper = (rec != kinds['paper_or_short_contribution_candidate'])
    md.append(f'Trong tập huấn luyện, {int(non_paper.sum())} bản ghi là kỷ yếu, tuyển tập hoặc sự kiện; '
              f'{int((non_paper & (y > 1)).sum())} bản ghi trong số đó được chấm trên mức 1. '
              'Số bài theo loại bản ghi (suy ra khi thu thập tóm tắt) và nhãn:\n')
    md.append(table(pd.crosstab(rec, y).rename_axis('loại bản ghi').reset_index()))

    md.append('## Bản ghi trùng\n')
    sizes = pd.Series(group).value_counts()
    multi = sizes[sizes > 1]
    agree = [len(set(y[group == g])) == 1 for g in multi.index]
    md.append(f'Bài trùng tiêu đề sau chuẩn hóa, hoặc trùng DOI hay liên kết Semantic Scholar, được gộp thành một '
              f'nhóm: {len(sizes)} nhóm, trong đó {len(multi)} nhóm có từ 2 bài ({int(multi.sum())} bài). Nhãn trong nhóm '
              f'giống nhau ở {sum(agree)}/{len(multi)} nhóm. Khi đánh giá, cả nhóm luôn nằm cùng một phần.\n')

    md.append('## Bản gần trùng\n')
    md.append(f'Hai tiêu đề là bản gần trùng khi độ tương tự cosin giữa hai vectơ TF-IDF (đếm từ có trọng số) từ '
              f'{num(NEAR, 1)} trở lên.\n')
    i, j, s = near_pairs(train.title.tolist())
    i, j = i[group[i] != group[j]], j[group[i] != group[j]]
    same = (y[i] == y[j]).mean() if len(i) else float('nan')
    md.append(f'Trong tập huấn luyện có {len(i)} cặp gần trùng nằm ở hai nhóm khác nhau, nên có thể rơi vào hai phần '
              f'chia khác nhau; {same:.0%} số cặp cùng nhãn.\n')
    ti, tj, _ = near_pairs(train.title.tolist(), test.title.tolist())
    md.append(f'Giữa tập huấn luyện và tập kiểm tra có {len(ti)} cặp, liên quan {len(set(tj))} bài kiểm tra.\n')
    if len(i):
        cut = lambda t: t if len(t) <= 70 else t[:67] + '...'
        ex = pd.DataFrame({'tiêu đề 1': [cut(t) for t in train.title.to_numpy()[i]], 'nhãn 1': y[i],
                           'tiêu đề 2': [cut(t) for t in train.title.to_numpy()[j]], 'nhãn 2': y[j]}).head(8)
        md.append(table(ex))

    md += [
        '',
        '## Dùng cho các bước sau',
        '- `data.load()` áp đúng cách làm sạch này cho mọi bước.',
        '- Nhóm công bố (bài trùng tiêu đề hoặc DOI) quyết định cách chia dữ liệu: bài cùng nhóm luôn nằm '
        'cùng một phần, để bài trùng không có mặt ở cả phần huấn luyện lẫn phần kiểm tra.',
        '- Tóm tắt có ghi chú rà soát định danh bị bỏ; việc có tóm tắt và độ dài tóm tắt là cột phụ của mô hình.',
        '- Bản ghi kỷ yếu và sự kiện không bị loại bằng tay; bước 3 kiểm luật kết hợp có tự tìm ra chúng không.',
        '',
    ]
    (args.out / 'quality.md').write_text('\n'.join(md))
    out = pd.concat([train.assign(split='train', group=group), test.assign(split='test', Label='', group=-1)])
    out[['split', 'id', 'title', 'abstract', 'venue', 'year', 'authors', 'doi', 'group', 'Label']].to_csv(
        args.out / 'papers.csv', index=False)
    print((args.out / 'quality.md').read_text())


if __name__ == '__main__':
    main()
