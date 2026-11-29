"""Этап 5: параметры классических моделей на всём train и проверка остатков."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from models import fit_arima, quiet
from research.common import BLUE, ORANGE, RESULTS, save, series_from_args


def residual_tests(name, resid):
    lb = acorr_ljungbox(resid, lags=[10, 50, 375])
    return {'Модель': name, 'SD': resid.std(), 'Эксцесс': stats.kurtosis(resid),
            **{f'Ljung–Box p, лаг {k}': p for k, p in zip(lb.index, lb['lb_pvalue'])}}


def main():
    _, _, y = series_from_args(__doc__)
    arima = fit_arima(y)
    ses = quiet(ExponentialSmoothing(y).fit)
    holt = quiet(ExponentialSmoothing(y, trend='add').fit)
    damped = quiet(ExponentialSmoothing(y, trend='add', damped_trend=True).fit)
    params = pd.DataFrame([
        {'Модель': 'ARIMA AIC', 'Параметры': f'order={arima.model.order}, trend={arima.model.trend}, '
         + ', '.join(f'{k}={v:.4f}' for k, v in zip(arima.param_names, arima.params))},
        {'Модель': 'SES', 'Параметры': f"α={ses.params['smoothing_level']:.4f}"},
        {'Модель': 'Holt', 'Параметры': f"α={holt.params['smoothing_level']:.4f}, "
         f"β={holt.params['smoothing_trend']:.4f}"},
        {'Модель': 'Holt damped', 'Параметры': f"α={damped.params['smoothing_level']:.4f}, "
         f"β={damped.params['smoothing_trend']:.4f}, φ={damped.params['damping_trend']:.4f}"},
    ])
    resid = np.asarray(arima.resid)[1:]
    tests = pd.DataFrame([residual_tests('ARIMA AIC', resid),
                          residual_tests('SES', np.asarray(ses.resid)[1:])])
    params.to_csv(RESULTS / 'classical_params.csv', index=False)
    tests.to_csv(RESULTS / 'residual_tests.csv', index=False)
    print(params.to_string(index=False), tests.round(4).to_string(index=False), sep='\n\n')

    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    plot_acf(resid, lags=400, ax=ax[0], zero=False, marker='', title='ACF остатков ARIMA')
    ax[0].set_ylim(-0.05, 0.05)
    z = (resid - resid.mean()) / resid.std()
    ax[1].hist(z, bins=200, range=(-10, 10), density=True, color=BLUE, log=True)
    grid = np.linspace(-10, 10, 400)
    ax[1].plot(grid, stats.norm.pdf(grid), color=ORANGE, label='N(0, 1)')
    ax[1].set(title='Стандартизованные остатки', ylim=(1e-5, 1))
    ax[1].legend(fontsize=8)
    save(fig, 'residuals.png')


if __name__ == '__main__':
    main()
