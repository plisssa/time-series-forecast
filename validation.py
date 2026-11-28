"""Протокол expanding-window: пять отсечек, прогноз блоком на 1000 шагов."""
import numpy as np
import pandas as pd

from evaluate import read_series, score

CUTOFFS = (45000, 46000, 47000, 48000, 49000)
HORIZON = 1000
TUNING_FOLDS = CUTOFFS[:4]


def load(path):
    t, y = read_series(path, 'y')
    return np.asarray(t), np.asarray(y, dtype=float)


def backtest(y, models, cutoffs=CUTOFFS, horizon=HORIZON):
    """Каждая модель обучается на y[:cutoff] и прогнозирует следующие horizon точек целиком."""
    rows = []
    for cutoff in cutoffs:
        train = y[:cutoff]
        t = np.arange(cutoff + 1, cutoff + horizon + 1)
        for name, forecast in models.items():
            pred = np.asarray(forecast(train, horizon), dtype=float)
            assert pred.shape == (horizon,) and np.isfinite(pred).all(), name
            rows.append(pd.DataFrame({'model': name, 'origin': cutoff, 't': t,
                                      'y_true': y[cutoff:cutoff + horizon], 'y_pred': pred}))
    return pd.concat(rows, ignore_index=True)


def fold_scores(predictions, y):
    """MAE, RMSE, MASE, R и Q по формулам evaluate.py для каждой модели и отсечки."""
    rows = []
    for (name, origin), g in predictions.groupby(['model', 'origin'], sort=False):
        s = score(y[:origin].tolist(), g['y_true'].tolist(), g['y_pred'].tolist())
        rows.append({'model': name, 'origin': origin, 'MAE': s['MAE'], 'RMSE': s['RMSE'],
                     'MASE': s['MASE'], 'R': s['relative_MAE'], 'Q': s['forecast_points_70']})
    return pd.DataFrame(rows)


def summarize(scores):
    """Выбор по среднему R отсечек 1–4; пятая отсечка показана отдельно."""
    tuning = scores[scores['origin'].isin(TUNING_FOLDS)]
    last = scores[scores['origin'] == CUTOFFS[-1]].set_index('model')
    table = tuning.groupby('model').agg(R_mean=('R', 'mean'), R_std=('R', 'std'),
                                        MAE_mean=('MAE', 'mean'), RMSE_mean=('RMSE', 'mean'),
                                        MASE_mean=('MASE', 'mean'))
    table['R_fold5'] = last['R']
    table['Q_mean'] = 70 * np.maximum(0, 1 - 0.3 * table['R_mean'])
    return table.sort_values(['R_mean', 'R_std'])
