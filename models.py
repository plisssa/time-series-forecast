"""Кандидаты прогноза. Каждая модель: f(train, horizon) -> массив прогнозов."""
import itertools
import warnings
from functools import partial

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from features import FEATURE_SETS, grid_forecast, recursive_forecast

SEED = 2026
PERIOD_CANDIDATE = 375
EWMA_ALPHAS = (0.5, 0.2, 0.05)
SMOOTHING_ALPHA = 0.2  # лучший α для EWMA-naive по отсечкам 1–4


def naive(y, horizon):
    return np.full(horizon, y[-1])


def drift(y, horizon):
    return y[-1] + np.arange(1, horizon + 1) * (y[-1] - y[0]) / (len(y) - 1)


def mean(y, horizon):
    return np.full(horizon, y.mean())


def seasonal_naive(y, horizon, period=PERIOD_CANDIDATE):
    return np.resize(y[-period:], horizon)


def smoothed(forecaster, alpha):
    """Тот же прогноз по причинно сглаженному ряду (EWMA, adjust=False)."""
    def forecast(y, horizon):
        return forecaster(pd.Series(y).ewm(alpha=alpha, adjust=False).mean().to_numpy(), horizon)
    return forecast


def quiet(fit):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fit()


def ses(y, horizon):
    return quiet(lambda: ExponentialSmoothing(y).fit()).forecast(horizon)


def holt(y, horizon, damped=False):
    model = ExponentialSmoothing(y, trend='add', damped_trend=damped)
    return quiet(model.fit).forecast(horizon)


def theta(y, horizon):
    model = ThetaModel(y, period=1, deseasonalize=False)
    return np.asarray(quiet(model.fit).forecast(horizon))


def fit_arima(y):
    """ARIMA(p,1,q), p,q ≤ 2, с дрейфом и без; порядок выбирается по AIC на train."""
    best = None
    for p, q, trend in itertools.product(range(3), range(3), ('n', 't')):
        result = quiet(ARIMA(y, order=(p, 1, q), trend=trend).fit)
        if best is None or result.aic < best.aic:
            best = result
    return best


def arima(y, horizon):
    return fit_arima(y).forecast(horizon)


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def forest():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.5,
                                 n_jobs=-1, random_state=SEED)


def boosting():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=50, l2_regularization=1.0,
                                         early_stopping=False, random_state=SEED)


def mlp(seed=SEED):
    net = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=300,
                       early_stopping=False, random_state=seed)
    return TransformedTargetRegressor(make_pipeline(StandardScaler(), net), transformer=StandardScaler())


def knn():
    """Прогноз как среднее будущих приращений 1000 самых похожих прошлых состояний."""
    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=1000))


def ml(regressor, groups, strategy, step=10):
    def forecast(y, horizon):
        if strategy == 'recursive':
            return recursive_forecast(y, horizon, regressor(), groups)
        return quiet(lambda: grid_forecast(y, horizon, regressor(), groups,
                                           direct=strategy == 'direct', step=step))
    return forecast


def average(forecasters):
    return lambda y, horizon: np.mean([f(y, horizon) for f in forecasters], axis=0)


def amplified(forecaster, gain):
    """Усиление прогнозного приращения: y(T) + gain·(ŷ − y(T))."""
    return lambda y, horizon: y[-1] + gain * (np.asarray(forecaster(y, horizon)) - y[-1])


def mlp_bag(groups, n=5):
    """Среднее пяти сетей с разными seed: разброс одной сети по seed велик."""
    return average([ml(partial(mlp, seed=SEED + k), groups, 'multioutput', step=5) for k in range(n)])


GROUPS = {
    'baseline': {
        'Naive': naive,
        'Drift': drift,
        'Mean': mean,
        'Seasonal naive 375': seasonal_naive,
        **{f'EWMA α={a}': smoothed(naive, a) for a in EWMA_ALPHAS},
    },
    'classical': {'SES': ses, 'Holt': holt, 'Holt damped': partial(holt, damped=True),
                  'Theta': theta, 'ARIMA AIC': arima},
    'ml': {
        **{f'Ridge {k}': ml(ridge, g, 'multioutput') for k, g in FEATURE_SETS.items()},
        **{f'RF {k}': ml(forest, g, 'multioutput') for k, g in FEATURE_SETS.items()},
        **{f'HGB {k}': ml(boosting, g, 'direct') for k, g in FEATURE_SETS.items()},
        **{f'MLP {k}': mlp_bag(g) for k, g in FEATURE_SETS.items()},
        **{f'kNN {k}': ml(knn, g, 'multioutput', step=1) for k, g in FEATURE_SETS.items()},
        'Ridge recursive L': ml(ridge, FEATURE_SETS['L'], 'recursive'),
        'HGB recursive L': ml(boosting, FEATURE_SETS['L'], 'recursive'),
        'Ridge L EWMA': smoothed(ml(ridge, FEATURE_SETS['L'], 'multioutput'), SMOOTHING_ALPHA),
        'MLP L EWMA': smoothed(mlp_bag(FEATURE_SETS['L']), SMOOTHING_ALPHA),
    },
}
MODELS = {name: f for group in GROUPS.values() for name, f in group.items()}


def ensemble(names, gain=1.0):
    return amplified(average([MODELS[n] for n in names]), gain)
