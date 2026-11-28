"""Этапы 1–2: паспорт данных и структура ряда."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

from research.common import BLUE, ORANGE, RESULTS, save, series_from_args
from validation import HORIZON


def passport(path, t, y):
    raw = pd.read_csv(path)
    d = np.diff(y)
    decimals = raw['y'].astype(str).str.split('.').str[1].str.len().fillna(0)
    robust_sd = 1.4826 * np.median(np.abs(d - np.median(d)))
    rows = {
        'Строк × столбцов': f'{raw.shape[0]} × {raw.shape[1]}',
        'Типы': ', '.join(f'{c}: {raw[c].dtype}' for c in raw),
        'Пропуски (NaN)': int(raw.isna().sum().sum()),
        'Дубли t / дубли строк': f'{raw["t"].duplicated().sum()} / {raw.duplicated().sum()}',
        't: начало, конец, шаг': f'{t[0]}, {t[-1]}, {set(np.diff(t).tolist())}',
        't монотонно возрастает': bool(np.all(np.diff(t) > 0)),
        'y: min / max': f'{y.min():.3f} / {y.max():.3f}',
        'y: среднее / медиана / SD': f'{y.mean():.3f} / {np.median(y):.3f} / {y.std():.3f}',
        'Знаков после запятой (макс.)': int(decimals.max()),
        'Повторы соседних значений': int((d == 0).sum()),
        'Точки на прямых отрезках': int(((np.abs(np.diff(d)) < 1e-9) & (d[1:] != 0)).sum()),
        'Δy: SD / робастная SD': f'{d.std():.4f} / {robust_sd:.4f}',
        'Δy: эксцесс': round(float(stats.kurtosis(d)), 1),
        'Δy: min / max': f'{d.min():.3f} / {d.max():.3f}',
        'Цель и горизонт': f'y(t), t = {t[-1] + 1}…{t[-1] + HORIZON}, один блок',
    }
    return pd.DataFrame({'Показатель': rows.keys(), 'Значение': rows.values()})


def stationarity(y):
    rows = []
    for name, x in [('y', y), ('Δy', np.diff(y))]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', InterpolationWarning)
            k = kpss(x, regression='c', nlags='auto', result_object=False)[1]
        bound = '≤' if k <= 0.01 else '≥' if k >= 0.1 else ''
        adf = adfuller(x, autolag='AIC', result_object=False)[1]
        rows.append({'Ряд': name, 'ADF p': f'{adf:.3g}', 'KPSS p': f'{bound}{k:.2f}'})
    return pd.DataFrame(rows)


def variance_ratio(y, steps=(1, 2, 5, 10, 20, 50, 100, 200, 375, 500, 750, 1000, 2000, 5000)):
    d = np.diff(y)
    rows = []
    for h in steps:
        inc = y[h:] - y[:-h]
        rows.append({'h': h, 'VR': inc.var() / (h * d.var()), 'SD приращения': inc.std(),
                     'MAE naive на шаге h': np.abs(inc).mean()})
    return pd.DataFrame(rows)


def period_scan(y, periods=range(2, 1001)):
    """Однофакторный F-тест: зависит ли среднее Δy от фазы t mod P."""
    d = np.diff(y)
    d = np.clip(d, *np.quantile(d, [0.005, 0.995]))
    pos = np.arange(1, len(y))
    rows = []
    for p in periods:
        phase = pos % p
        n = np.bincount(phase, minlength=p)
        means = np.bincount(phase, d, minlength=p) / n
        between = np.sum(n * (means - d.mean()) ** 2) / (p - 1)
        within = np.sum((d - means[phase]) ** 2) / (len(d) - p)
        f = between / within
        rows.append({'period': p, 'F': f, 'p': stats.f.sf(f, p - 1, len(d) - p)})
    return pd.DataFrame(rows)


def figures(t, y, scan):
    d = np.diff(y)
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    ax[0].plot(t, y, color=BLUE, lw=0.5)
    ax[0].set_ylabel('y')
    ax[1].plot(t[1:], d, color=BLUE, lw=0.4)
    ax[1].set(ylabel='Δy', xlabel='t')
    save(fig, 'series.png')

    roll = pd.Series(y).rolling(1000)
    vol = pd.Series(d).rolling(1000).std()
    fig, ax = plt.subplots(3, 1, figsize=(10, 5.4), sharex=True)
    ax[0].plot(t, roll.mean(), color=BLUE)
    ax[0].set_ylabel('среднее y')
    ax[1].plot(t, roll.std(), color=BLUE)
    ax[1].set_ylabel('SD y')
    ax[2].plot(t[1:], vol, color=BLUE)
    ax[2].axhline(np.nanmedian(vol), color=ORANGE, ls='--', lw=1, label='медиана')
    ax[2].set(ylabel='SD Δy', xlabel='t (скользящее окно 1000 шагов)')
    ax[2].legend(fontsize=8)
    save(fig, 'rolling.png')

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    plot_acf(y, lags=2000, ax=ax[0], fft=True, marker='', title='ACF y')
    plot_acf(d, lags=40, ax=ax[1], fft=True, zero=False, title='ACF Δy')
    plot_pacf(d, lags=40, ax=ax[2], method='ywm', zero=False, title='PACF Δy')
    for a in ax[1:]:
        a.set_ylim(-0.1, 0.05)
    save(fig, 'acf.png')

    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(scan['period'], -np.log10(scan['p']), color=BLUE, lw=0.8)
    ax.axhline(-np.log10(0.05 / len(scan)), color=ORANGE, ls='--', lw=1,
               label='порог 0.05 с поправкой Бонферрони')
    ax.set(xlabel='период P, шагов', ylabel='−log10 p')
    ax.legend(fontsize=8)
    save(fig, 'period_scan.png')


def main():
    args, t, y = series_from_args(__doc__)
    tables = {'passport': passport(args.train, t, y), 'stationarity': stationarity(y),
              'variance_ratio': variance_ratio(y)}
    scan = period_scan(y)
    tables['period_scan_top'] = scan.nsmallest(5, 'p')
    for name, table in tables.items():
        table.to_csv(RESULTS / f'{name}.csv', index=False)
        print(table.to_string(index=False), end='\n\n')
    figures(t, y, scan)


if __name__ == '__main__':
    main()
