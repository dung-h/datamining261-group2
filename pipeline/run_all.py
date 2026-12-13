"""Run the whole data-mining process in order, from the competition zip to the submission file.

  python pipeline/run_all.py               # steps 1-4, 6, 7, 8a on CPU; step 5 uses the saved network outputs in frozen/
  python pipeline/run_all.py --retrain     # also step 5b on GPU (minutes): retrain on all papers, rebuild the submission
  python pipeline/run_all.py --curve       # also step 8b on GPU (about 50 minutes): learning curve of the method
  python pipeline/run_all.py --full        # all of the above and step 5a on GPU (about 2 hours more)

Steps: 1 prepare (clean, integrate, duplicates) -> 2 explore -> 3 patterns (association rules) -> 4 clusters and outliers
-> 5 classification (5a nested selection, 5b final training) -> 6 evaluate -> 7 submit -> 8 errors and limits
(8a error analysis and ceiling, 8b learning curve).
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(*args):
    print('\n$ python pipeline/' + ' '.join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, str(HERE / args[0]), *map(str, args[1:])], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--retrain', action='store_true')
    ap.add_argument('--curve', action='store_true')
    ap.add_argument('--full', action='store_true')
    args = ap.parse_args()
    for step in ('prepare.py', 'explore.py', 'patterns.py', 'clusters.py'):
        run(step)
    arrays = HERE / 'frozen'
    if args.full:
        run('select_settings.py', '--out', HERE / 'runs/nested')
        arrays = HERE / 'runs/nested'
    run('validate.py', '--arrays', arrays)
    run('submit.py', '--arrays', arrays)
    run('errors.py', '--arrays', arrays)
    if args.retrain or args.full:
        if (HERE / 'runs/final').exists():
            sys.exit('pipeline/runs/final đã tồn tại từ lần huấn luyện trước; đổi tên hoặc xóa thư mục này rồi chạy lại.')
        run('train.py', '--out', HERE / 'runs/final')
        out = HERE.parent / 'results/7_submit'
        run('submit.py', '--arrays', HERE / 'runs/final', '--out', out / 'retrained.csv',
            '--reference', out / 'submission.csv')
    if args.curve or args.full:
        run('learning_curve.py')


if __name__ == '__main__':
    main()
