"""Step 2, data understanding: label distribution, a venue x year cube, train-test shift and figures (CPU, seconds).

  python pipeline/explore.py      # writes results/2_explore/summary.md and results/2_explore/*.png
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

import data
import patterns
from prepare import num, table

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent


def cube(frame, rows, cols):
    """Pivot of paper count, share worth reading (label > 1) and mean usefulness (label - 1) / 4."""
    g = frame.groupby([rows, cols])
    out = pd.DataFrame(dict(n=g.size(), read=g.read.mean(), gain=g.gain.mean())).reset_index()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE.parent / 'results/2_explore')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, test = data.load()
    for f in (train, test):
        f['band'] = f.year.map(patterns.year_band)
        f['title_words'] = f.title.str.split().str.len()
    train['y'] = train.Label.astype(int)
    train['read'] = (train.y > 1).astype(float)
    train['gain'] = (train.y - 1) / 4
    md = ['# Bước 2: hiểu dữ liệu\n']
    cols = {'venue': 'hội nghị', 'band': 'nhóm năm', 'n': 'số bài', 'read': 'tỷ lệ đáng đọc', 'gain': 'độ hữu ích',
            'test_n': 'số bài kiểm tra'}

    dist = train.y.value_counts().sort_index()
    md.append('## Phân bố nhãn\n')
    md.append(f'Bài đáng đọc (nhãn 2–5) chiếm {num(100 * train.read.mean(), 1)}%; nhãn 1 là nhãn phổ biến nhất '
              f'({num(100 * dist[1] / len(train), 1)}%).\n')
    md.append(table(pd.DataFrame({'nhãn': dist.index, 'số bài': dist.to_numpy(), 'tỷ lệ': (dist / len(train)).round(3)})))

    md.append('## Theo hội nghị\n')
    md.append('Tỷ lệ đáng đọc của mỗi hội nghị là phần bài có nhãn 2–5; độ hữu ích là trung bình của (nhãn − 1) / 4.\n')
    v = train.groupby('venue').agg(n=('y', 'size'), read=('read', 'mean'), gain=('gain', 'mean')).reset_index()
    v['test_n'] = v.venue.map(test.venue.value_counts()).fillna(0).astype(int)
    md.append(table(v.round(3).rename(columns=cols)))
    md.append('## Theo nhóm năm\n')
    b = train.groupby('band').agg(n=('y', 'size'), read=('read', 'mean'), gain=('gain', 'mean')).reset_index()
    b['test_n'] = b.band.map(test.band.value_counts()).fillna(0).astype(int)
    md.append(table(b.round(3).rename(columns=cols)))

    md.append('## Khối hội nghị × nhóm năm (số bài, tỷ lệ đáng đọc, độ hữu ích trung bình)\n')
    c = cube(train, 'venue', 'band')
    md.append(table(c.round(3).rename(columns=cols)))
    pivot = c.pivot(index='venue', columns='band', values='read')[['<=2018', '2019-2022', '>=2023']]

    md.append('## Khác biệt giữa tập huấn luyện và tập kiểm tra\n')
    shift = pd.DataFrame(dict(train=train.venue.value_counts(normalize=True),
                              test=test.venue.value_counts(normalize=True))).fillna(0).round(3)
    md.append('Tỷ lệ bài của từng hội nghị trong mỗi tập:\n')
    md.append(table(shift.rename(columns={'train': 'huấn luyện', 'test': 'kiểm tra'}).rename_axis('hội nghị').reset_index()))
    md.append(f'Số từ trung bình của tiêu đề: {num(train.title_words.mean(), 1)} ở tập huấn luyện, '
              f'{num(test.title_words.mean(), 1)} ở tập kiểm tra.\n')

    md.append('## Độ dài tiêu đề theo nhãn\n')
    words = train.groupby('y').title_words.agg(['mean', 'median'])
    md.append(f'Trung vị số từ của tiêu đề là {num(words["median"].iloc[0], 0)} ở mọi nhãn và trung bình chỉ dao động '
              f'từ {num(words["mean"].min(), 1)} đến {num(words["mean"].max(), 1)}, nên độ dài tiêu đề không phân biệt '
              'được nhãn.\n')
    md.append(table(pd.DataFrame({'nhãn': words.index, 'trung bình': [num(v, 1) for v in words['mean']],
                                  'trung vị': [num(v, 0) for v in words['median']]})))

    md.append('## Tác giả xuất hiện nhiều nhất\n')
    au = train.assign(author=train.authors.str.split(',')).explode('author')
    au['author'] = au.author.str.strip()
    au = au[au.author != '']
    top = au.groupby('author').agg(n=('y', 'size'), read=('read', 'mean'), gain=('gain', 'mean'))
    md.append(table(top.sort_values('n', ascending=False).head(15).round(3).reset_index().rename(
        columns={**cols, 'author': 'tác giả'})))
    seen = set(top.index[top.n >= 3])
    hit = test.authors.map(lambda s: any(a.strip() in seen for a in s.split(','))).mean()
    md.append(f'{hit:.0%} bài kiểm tra có ít nhất một tác giả xuất hiện từ ba lần trở lên trong tập huấn luyện, nên '
              'tác giả là thông tin lặp lại giữa hai tập.\n')

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    ax[0].bar(dist.index, dist.to_numpy(), color='#5f5e5a')
    ax[0].set(title='Phân bố nhãn (train)', xlabel='nhãn', ylabel='số bài')
    ax[1].bar(v.venue, v.read, color='#534ab7')
    ax[1].set(title='Tỷ lệ đáng đọc theo hội nghị', ylim=(0, 1))
    im = ax[2].imshow(pivot.to_numpy(), cmap='Purples', vmin=0, vmax=1)
    ax[2].set_xticks(range(pivot.shape[1]), ['≤2018', '2019–22', '≥2023'])
    ax[2].tick_params(axis='x', labelrotation=30)
    ax[2].set_yticks(range(pivot.shape[0]), pivot.index)
    ax[2].set_title('Tỷ lệ đáng đọc: hội nghị × năm')
    for (i, j), val in np.ndenumerate(pivot.to_numpy()):
        ax[2].text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=8)
    fig.colorbar(im, ax=ax[2])
    fig.tight_layout()
    fig.savefig(args.out / 'overview.png', dpi=150)
    md += [
        '',
        '## Dùng cho các bước sau',
        '- Tỷ lệ đáng đọc khác nhau rõ theo hội nghị và năm, nên hai thông tin này là cột phụ của mô hình.',
        '- Tập kiểm tra lệch về hội nghị so với tập huấn luyện, nên bước 6 báo H theo từng hội nghị.',
        '- Tác giả lặp lại nhiều giữa tập huấn luyện và tập kiểm tra; tác giả là một loại mục trong luật kết hợp ở bước 3.',
        '',
    ]
    (args.out / 'summary.md').write_text('\n'.join(md))
    print((args.out / 'summary.md').read_text())


if __name__ == '__main__':
    main()
