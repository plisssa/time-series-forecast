"""Этапы 7–8: детектор скачков и режимов волатильности. События не удаляются."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from research.common import BLUE, GREY, ORANGE, RESULTS, TEAL, save, series_from_args
from validation import CUTOFFS, HORIZON

WINDOW = 1000
Z_THRESHOLD = 8
VOL_RATIO = 1.5
REVERT_STEPS = 20


def robust_z(y):
    """z-оценка Δy по медиане и MAD предыдущих WINDOW шагов (только прошлое)."""
    d = pd.Series(np.diff(y))
    med = d.rolling(WINDOW).median().shift(1)
    mad = (d - med).abs().rolling(WINDOW).median().shift(1) * 1.4826
    return ((d - med) / mad).to_numpy()


def jumps(t, y, z):
    idx = np.flatnonzero(np.abs(z) > Z_THRESHOLD) + 1
    idx = idx[idx + REVERT_STEPS < len(y)]
    size = y[idx] - y[idx - 1]
    after = y[idx + REVERT_STEPS] - y[idx - 1]
    kind = np.where(np.abs(after) < 0.5 * np.abs(size), 'выброс (возврат)', 'сдвиг уровня')
    return pd.DataFrame({'t': t[idx], 'z': z[idx - 1], 'Δy': size,
                         f'изменение через {REVERT_STEPS}': after, 'тип': kind})


def best_period(times, periods=np.arange(300, 450.01, 0.1)):
    """Период, при котором моменты событий сильнее всего концентрируются по фазе (тест Рэлея)."""
    r = np.array([np.abs(np.exp(2j * np.pi * times / p).mean()) for p in periods])
    k = r.argmax()
    n = len(times)
    p_value = np.exp(-n * r[k] ** 2) * len(periods)
    return periods[k], r[k], min(p_value, 1.0)


def regimes(t, y):
    """Периоды, где SD Δy за последние WINDOW шагов выше VOL_RATIO медиан; разрывы < WINDOW склеиваются."""
    vol = pd.Series(np.diff(y)).rolling(WINDOW).std()
    ratio = (vol / vol.median()).to_numpy()
    high = np.flatnonzero(ratio > VOL_RATIO)
    gaps = np.flatnonzero(np.diff(high) > WINDOW)
    starts, ends = high[np.r_[0, gaps + 1]], high[np.r_[gaps, len(high) - 1]]
    return pd.DataFrame({'начало t': t[1:][starts], 'конец t': t[1:][ends],
                         'макс. SD/медиана': [ratio[a:b + 1].max() for a, b in zip(starts, ends)]})


def main():
    _, t, y = series_from_args(__doc__)
    z = robust_z(y)
    finite = np.abs(z[np.isfinite(z)])
    thresholds = pd.DataFrame({'порог |z|': [4, 5, 6, 8, 10],
                               'событий': [int((finite > c).sum()) for c in (4, 5, 6, 8, 10)],
                               'ожидалось при N(0,1)': [len(finite) * 2 * stats.norm.sf(c) for c in (4, 5, 6, 8, 10)]})
    events = jumps(t, y, z)
    period, strength, p_value = best_period(events['t'].to_numpy())
    events['фаза'] = (events['t'] % period).round(1)
    regime = regimes(t, y)
    in_folds = [{'отсечка': c, 'событий в горизонте': int(events['t'].between(c + 1, c + HORIZON).sum())}
                for c in CUTOFFS]

    thresholds.to_csv(RESULTS / 'anomaly_thresholds.csv', index=False)
    events.to_csv(RESULTS / 'anomaly_events.csv', index=False)
    regime.to_csv(RESULTS / 'regimes.csv', index=False)
    summary = {'событий': len(events), 'выбросов': int((events['тип'] == 'выброс (возврат)').sum()),
               'период фазы': round(period, 1), 'R Рэлея': round(strength, 3), 'p (Бонферрони)': p_value}
    pd.Series(summary).to_csv(RESULTS / 'anomaly_summary.csv', header=False)
    print(thresholds.round(4).to_string(index=False), pd.Series(summary).to_string(),
          regime.round(2).to_string(index=False), pd.DataFrame(in_folds).to_string(index=False), sep='\n\n')

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={'width_ratios': [3, 1.2]})
    ax[0].plot(t, y, color=GREY, lw=0.4)
    for _, r in regime.iterrows():
        ax[0].axvspan(r['начало t'], r['конец t'], color=ORANGE, alpha=0.15)
    for kind, color in [('выброс (возврат)', TEAL), ('сдвиг уровня', BLUE)]:
        e = events[events['тип'] == kind]
        ax[0].scatter(e['t'], y[e['t'] - 1], s=10, color=color, label=kind, zorder=3)
    ax[0].set(xlabel='t', ylabel='y')
    ax[0].legend(fontsize=8, loc='upper left')
    ax[1].hist(events['фаза'], bins=30, range=(0, period), color=BLUE)
    ax[1].set(xlabel=f't mod {period:.1f}', ylabel='событий')
    save(fig, 'anomalies.png')


if __name__ == '__main__':
    main()
