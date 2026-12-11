"""Этапы 8–9: интервальный прогноз по эмпирическим квантилям h-шаговых изменений train."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import origins
from research.common import BLUE, GREY, ORANGE, RESULTS, save, series_from_args
from solution import forecast
from validation import CUTOFFS, HORIZON

LEVELS = {'80%': (0.10, 0.90), '95%': (0.025, 0.975)}
RECENT = 10000


def increment_quantiles(train, horizon, probs, step=10):
    """Квантили y[s+h] - y[s] по всем точкам s внутри train."""
    idx = origins(len(train), horizon, step)
    inc = train[idx[:, None] + np.arange(1, horizon + 1)] - train[idx][:, None]
    return np.quantile(inc, probs, axis=0)


def pinball(y, q, tau):
    e = y - q
    return np.mean(np.maximum(tau * e, (tau - 1) * e))


def main():
    _, t, y = series_from_args(__doc__)
    pred = pd.read_csv(RESULTS.parent / 'validation_predictions.csv')
    selection = json.loads((RESULTS / 'selection.json').read_text())
    final = selection['model']
    probs = sorted({p for pair in LEVELS.values() for p in pair})
    rows = []
    for window in (None, RECENT):
        for cutoff in CUTOFFS:
            train, truth = y[:cutoff], y[cutoff:cutoff + HORIZON]
            point = pred[(pred['model'] == final) & (pred['origin'] == cutoff)]['y_pred'].to_numpy()
            q = dict(zip(probs, increment_quantiles(train[-window if window else 0:], HORIZON, probs)))
            row = {'история': f'последние {window}' if window else 'вся', 'отсечка': cutoff}
            for level, (lo, hi) in LEVELS.items():
                low, high = point + q[lo], point + q[hi]
                row[f'покрытие {level}'] = np.mean((truth >= low) & (truth <= high))
                row[f'ширина {level}'] = np.mean(high - low)
            row['pinball 0.1'] = pinball(truth, point + q[0.10], 0.10)
            row['pinball 0.9'] = pinball(truth, point + q[0.90], 0.90)
            rows.append(row)
    table = pd.DataFrame(rows)
    means = table.drop(columns='отсечка').groupby('история', sort=False).mean().reset_index()
    table = pd.concat([table, means.assign(отсечка='среднее')], ignore_index=True)
    table.to_csv(RESULTS / 'intervals.csv', index=False)
    print(table.round(3).to_string(index=False))

    point = forecast(y, HORIZON)
    q = dict(zip(probs, increment_quantiles(y[-RECENT:], HORIZON, probs)))
    future = np.arange(t[-1] + 1, t[-1] + HORIZON + 1)
    pd.DataFrame({'t': future, 'y_pred': point, **{f'q{p}': point + q[p] for p in probs}}).to_csv(
        RESULTS / 'final_intervals.csv', index=False)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(t[-3000:], y[-3000:], color=GREY, lw=0.6, label='train')
    for level, (lo, hi) in LEVELS.items():
        ax.fill_between(future, point + q[lo], point + q[hi], color=BLUE, alpha=0.15, label=level)
    ax.plot(future, point, color=ORANGE, lw=1.5, label=f"прогноз: {' + '.join(selection['components'])} ×{selection['gain']}")
    ax.plot(future, np.full(HORIZON, y[-1]), color=GREY, ls='--', lw=1, label='naive')
    ax.set(xlabel='t', ylabel='y')
    ax.legend(fontsize=8, ncol=3, loc='lower left')
    save(fig, 'final_forecast.png')


if __name__ == '__main__':
    main()
