"""Самопроверка по разделу 8: формат, воспроизводимость и пять локальных отсечек через evaluate.py."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import read_series
from features import FEATURE_SETS, HISTORY, make_features
from solution import FINAL, GAIN
from validation import CUTOFFS, HORIZON

ROOT = Path(__file__).resolve().parent


def run(*args):
    out = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True, capture_output=True, text=True)
    return out.stdout


def check_causality(y, cutoff=CUTOFFS[0]):
    """Изменение значений после отсечки не меняет ни одного признака до неё."""
    changed = y.copy()
    changed[cutoff:] += 1000
    idx = np.arange(HISTORY - 1, cutoff)
    assert np.array_equal(make_features(y, idx, FEATURE_SETS['LMV']),
                          make_features(changed, idx, FEATURE_SETS['LMV'])), 'признаки зависят от будущего'
    print(f'признаки причинны: {len(idx)} точек до отсечки {cutoff} не изменились')


def check_format(path, first_t):
    t, y = read_series(path, 'y_pred')
    assert t == list(range(first_t, first_t + HORIZON)), f'{path}: неверные t'
    assert pd.read_csv(path).columns.tolist() == ['t', 'y_pred'] and np.isfinite(y).all()
    return np.asarray(y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', default=str(ROOT / 'data' / 'train.csv'))
    args = parser.parse_args()
    data = pd.read_csv(args.train)
    check_causality(data['y'].to_numpy(dtype=float))
    selection = json.loads((ROOT / 'results' / 'selection.json').read_text())
    assert (FINAL, GAIN) == (selection['components'], selection['gain']), 'solution.py не совпадает с выбором по валидации'
    validation = pd.read_csv(ROOT / 'validation_predictions.csv')
    assert validation.columns.tolist() == ['model', 'origin', 't', 'y_true', 'y_pred']

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run('baseline_example.py', '--train', args.train, '--output', tmp / 'naive.csv', '--horizon', HORIZON)
        check_format(tmp / 'naive.csv', len(data) + 1)
        run('solution.py', '--train', args.train, '--output', tmp / 'repeat.csv', '--horizon', HORIZON)
        submitted = check_format(ROOT / 'predictions.csv', len(data) + 1)
        repeat = check_format(tmp / 'repeat.csv', len(data) + 1)
        assert np.all(np.abs(submitted - repeat) <= 1e-6 + 1e-6 * np.abs(submitted)), 'прогноз не воспроизводится'
        print(f'predictions.csv: формат верен, расхождение с повторным запуском {np.abs(submitted - repeat).max():.1e}')

        rows = []
        for cutoff in CUTOFFS:
            data.iloc[:cutoff].to_csv(tmp / 'local_train.csv', index=False)
            data.iloc[cutoff:cutoff + HORIZON].to_csv(tmp / 'local_truth.csv', index=False)
            run('solution.py', '--train', tmp / 'local_train.csv', '--output', tmp / 'local_predictions.csv')
            metrics = json.loads(run('evaluate.py', '--train', tmp / 'local_train.csv',
                                     '--truth', tmp / 'local_truth.csv', '--pred', tmp / 'local_predictions.csv'))
            fold = validation[(validation['model'] == selection['model']) & (validation['origin'] == cutoff)]
            local = pd.read_csv(tmp / 'local_predictions.csv')['y_pred'].to_numpy()
            rows.append({'отсечка': cutoff, **metrics, 'совпадает с backtest': np.allclose(local, fold['y_pred'], atol=1e-5)})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / 'results' / 'selfcheck.csv', index=False)
    print(table[['отсечка', 'MAE', 'RMSE', 'MASE', 'relative_MAE', 'forecast_points_70',
                 'совпадает с backtest']].round(4).to_string(index=False))
    assert table['совпадает с backtest'].all()


if __name__ == '__main__':
    main()
