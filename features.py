"""Причинные признаки и стратегии ML-прогноза на 1000 шагов."""
import numpy as np
from sklearn.base import clone

LAGS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
MEAN_WINDOWS = (10, 50, 200, 1000)
VOL_WINDOWS = (50, 500)
HISTORY = max(LAGS) + 1
GRID = np.array([1, 2, 5, 10, 20, 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000])
FEATURE_SETS = {
    'L': ('lags',),
    'LM': ('lags', 'means'),
    'LMV': ('lags', 'means', 'vol'),
}


def window_mean(cum, idx, w):
    return (cum[idx + 1] - cum[idx + 1 - w]) / w


def make_features(y, idx, groups):
    """Признаки для точек idx; используется только y[:idx + 1]."""
    idx = np.asarray(idx)
    cols = []
    if 'lags' in groups:
        cols += [y[idx] - y[idx - lag] for lag in LAGS]
    if 'means' in groups:
        cum = np.r_[0.0, np.cumsum(y)]
        cols += [y[idx] - window_mean(cum, idx, w) for w in MEAN_WINDOWS]
    if 'vol' in groups:
        d = np.r_[0.0, np.diff(y)]
        cum1, cum2 = np.r_[0.0, np.cumsum(d)], np.r_[0.0, np.cumsum(d * d)]
        for w in VOL_WINDOWS:
            m = window_mean(cum1, idx, w)
            cols.append(np.sqrt(np.maximum(window_mean(cum2, idx, w) - m * m, 0.0)))
    return np.column_stack(cols)


def origins(n, h_max, step):
    """Точки отсчёта обучающих примеров: цель y[s + h_max] не выходит за train."""
    idx = np.arange(n - 1 - h_max, HISTORY - 2, -step)[::-1]
    assert idx[0] >= HISTORY - 1 and idx[-1] + h_max <= n - 1
    return idx


def grid_forecast(y, horizon, regressor, groups, direct=False, step=10):
    """Direct / multi-output: приращения y[s+h] - y[s] на сетке GRID, затем интерполяция."""
    if horizon > GRID[-1]:
        raise ValueError(f'горизонт больше {GRID[-1]}')
    idx = origins(len(y), GRID[-1], step)
    X = make_features(y, idx, groups)
    Y = y[idx[:, None] + GRID] - y[idx][:, None]
    x_last = make_features(y, [len(y) - 1], groups)
    if direct:
        increments = [clone(regressor).fit(X, Y[:, j]).predict(x_last)[0] for j in range(len(GRID))]
    else:
        increments = clone(regressor).fit(X, Y).predict(x_last)[0]
    steps = np.arange(1, horizon + 1)
    return y[-1] + np.interp(steps, np.r_[0, GRID], np.r_[0.0, increments])


def recursive_forecast(y, horizon, regressor, groups):
    """Recursive: модель на один шаг, дальше подставляем собственные прогнозы."""
    idx = origins(len(y), 1, 1)
    model = clone(regressor).fit(make_features(y, idx, groups), y[idx + 1] - y[idx])
    buf = np.r_[y[-HISTORY:], np.zeros(horizon)]
    for k in range(horizon):
        s = HISTORY - 1 + k
        step = model.predict(make_features(buf[:s + 1], [s], groups))[0]
        buf[s + 1] = buf[s] + step
    return buf[HISTORY:]
