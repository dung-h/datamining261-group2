"""Step 4, clustering and outliers on title + abstract text (CPU, under a minute).

K-means on TF-IDF reduced by SVD, with K chosen by silhouette; then per-cluster label profile and the local outlier factor.
Labels are never used to fit; they are only read to describe clusters and outliers.
  python pipeline/clusters.py     # writes results/4_clusters/summary.md and clusters.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import normalize

import data
from prepare import num, table

HERE = Path(__file__).resolve().parent
SEED = 20261209
KS = range(4, 13)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE.parent / 'results/4_clusters')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, test = data.load()
    both = pd.concat([train.assign(split='train'), test.assign(split='test', Label='0')], ignore_index=True)
    text = (both.title + '. ' + both.abstract).tolist()
    vec = TfidfVectorizer(stop_words='english', min_df=3, max_df=0.5, sublinear_tf=True)
    T = vec.fit_transform(text)
    X = normalize(TruncatedSVD(100, random_state=SEED).fit_transform(T))
    md = ['# Bước 4: phân cụm và ngoại lai\n',
          f'Bước này nhóm các bài theo chủ đề để xem sở thích của người chấm có đi theo chủ đề hay không. Văn bản đưa '
          f'vào là tiêu đề cộng tóm tắt của cả {len(both)} bài huấn luyện và kiểm tra, không dùng nhãn. Mỗi bài được '
          f'biểu diễn bằng vectơ TF-IDF (đếm từ có trọng số) trên {T.shape[1]} từ, rút xuống 100 chiều bằng SVD (phân rã '
          f'giá trị suy biến), rồi gom bằng K-means. Kết quả chỉ để mô tả; mô hình dự đoán không dùng nhãn cụm.\n',
          '## Chọn số cụm\n',
          'Số cụm K được chọn theo hệ số tách cụm silhouette (từ −1 đến 1, càng cao càng tách rõ). Hệ số lớn nhất '
          'chỉ khoảng 0,06, nên các cụm tách nhau yếu và chỉ dùng để mô tả chủ đề.\n']
    sil = {k: silhouette_score(X, KMeans(k, n_init=10, random_state=SEED).fit_predict(X), sample_size=2000,
                               random_state=SEED) for k in KS}
    k = max(sil, key=sil.get)
    md.append(table(pd.DataFrame({'K': list(sil), 'hệ số silhouette': [num(v, 4) for v in sil.values()]})))
    md.append(f'K = {k} có hệ số cao nhất ({num(sil[k], 4)}) nên được chọn.\n')
    km = KMeans(k, n_init=10, random_state=SEED).fit(X)
    both['cluster'] = km.labels_
    terms = np.array(vec.get_feature_names_out())
    tr = both.split == 'train'
    y = both.Label.astype(int)
    rows = []
    for c in range(k):
        m = (both.cluster == c).to_numpy()
        top = terms[np.asarray(T[m].mean(0)).ravel().argsort()[::-1][:6]]
        mt = m & tr.to_numpy()
        rows.append({'cụm': c, 'bài huấn luyện': int(mt.sum()), 'bài kiểm tra': int((m & ~tr.to_numpy()).sum()),
                     'tỷ lệ đáng đọc': round(float((y[mt] > 1).mean()), 3),
                     'độ hữu ích': round(float(((y[mt] - 1) / 4).mean()), 3), 'từ đặc trưng': ', '.join(top)})
    frame = pd.DataFrame(rows)
    ari = adjusted_rand_score(y[tr], both.cluster[tr])
    lo, hi = frame.loc[frame['tỷ lệ đáng đọc'].idxmin()], frame.loc[frame['tỷ lệ đáng đọc'].idxmax()]
    md.append(f'## Kết quả với {k} cụm\n')
    md.append(f'Tỷ lệ bài đáng đọc khác nhau rõ giữa các cụm, từ {num(lo["tỷ lệ đáng đọc"])} ở cụm {int(lo["cụm"])} '
              f'(từ đặc trưng: {lo["từ đặc trưng"].split(", ")[0]}, {lo["từ đặc trưng"].split(", ")[1]}) đến '
              f'{num(hi["tỷ lệ đáng đọc"])} ở cụm {int(hi["cụm"])} ({hi["từ đặc trưng"].split(", ")[0]}, '
              f'{hi["từ đặc trưng"].split(", ")[1]}). "Độ hữu ích" là trung bình của (nhãn − 1) / 4.\n')
    md.append(table(frame))
    md.append(f'Chỉ số Rand hiệu chỉnh (đo mức trùng giữa cụm và năm mức nhãn, 0 là ngẫu nhiên, 1 là trùng hẳn) trong '
              f'tập huấn luyện là {num(ari)}. Cụm theo chủ đề vì vậy không đoán được mức nhãn, dù tỷ lệ đáng đọc khác nhau.\n')

    lof = LocalOutlierFactor(n_neighbors=20, metric='cosine').fit(X)
    score = -lof.negative_outlier_factor_
    both['outlier_score'] = score
    cut = np.quantile(score, 0.99)
    out = both[score >= cut].sort_values('outlier_score', ascending=False)
    md.append('## Ngoại lai\n')
    labels = out[out.split == 'train'].Label.astype(int).value_counts().sort_index()
    md.append(f'Ngoại lai là 1% số bài có điểm LOF (mức lệch so với láng giềng gần nhất) cao nhất: {len(out)} bài. '
              f'Trong số {int(labels.sum())} bài huấn luyện của nhóm này, {int(labels.get(1, 0))} bài nhãn 1; số bài '
              f'theo nhãn 2, 3, 4, 5 lần lượt là {", ".join(str(int(labels.get(i, 0))) for i in (2, 3, 4, 5))}. '
              f'{int((out.abstract == "").sum())} bài không có tóm tắt. Mười hai bài đứng đầu:\n')
    top_out = out[['split', 'id', 'title', 'Label']].head(12)
    md.append(table(pd.DataFrame({'tập': top_out.split.map({'train': 'huấn luyện', 'test': 'kiểm tra'}),
                                  'mã bài': top_out.id, 'tiêu đề': top_out.title.str.slice(0, 90),
                                  'nhãn': top_out.Label.where(top_out.split == 'train', 'chưa biết')})))
    both[['split', 'id', 'cluster', 'outlier_score']].to_csv(args.out / 'clusters.csv', index=False)
    md += [
        '',
        '## Dùng cho các bước sau',
        '- Các cụm khác nhau rõ về tỷ lệ đáng đọc nhưng chỉ số Rand hiệu chỉnh với nhãn gần 0: chủ đề chỉ '
        'giải thích một phần sở thích. Mô hình dùng bộ mã hóa văn bản thay vì nhãn cụm.',
        '- Ngoại lai chủ yếu là trang bìa kỷ yếu và bản ghi lạ; bước 8a kiểm mô hình xử lý chúng thế nào.',
        '- Cụm xe tự hành xuất hiện do trùng chữ viết tắt CAV; giữ nguyên vì nhãn của chúng vẫn là đánh giá '
        'thật của người chấm.',
        '',
    ]
    (args.out / 'summary.md').write_text('\n'.join(md))
    print((args.out / 'summary.md').read_text())


if __name__ == '__main__':
    main()
