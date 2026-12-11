"""Анимация walk-forward: на каждой отсечке будущее открывается постепенно."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

from research.common import BLUE, FIGURES, GREY, ORANGE, RESULTS, TEAL, series_from_args
from validation import CUTOFFS, HORIZON

STEPS = 20
HISTORY = 1500


def main():
    _, t, y = series_from_args(__doc__)
    final = json.loads((RESULTS / 'selection.json').read_text())['model']
    pred = pd.read_csv(RESULTS.parent / 'validation_predictions.csv')
    pred = pred[pred['model'] == final]
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=90)
    frames = [(c, k) for c in CUTOFFS for k in range(STEPS + 6)]

    def draw(frame):
        cutoff, k = frame
        shown = HORIZON * min(k, STEPS) // STEPS
        fold = pred[pred['origin'] == cutoff]
        truth = y[cutoff:cutoff + shown]
        ax.clear()
        ax.plot(t[cutoff - HISTORY:cutoff], y[cutoff - HISTORY:cutoff], color=GREY, lw=0.7)
        ax.plot(t[cutoff:cutoff + shown], truth, color=BLUE, lw=0.8, label='факт')
        ax.plot(fold['t'], np.full(HORIZON, y[cutoff - 1]), color=TEAL, ls='--', lw=1, label='naive')
        ax.plot(fold['t'], fold['y_pred'], color=ORANGE, lw=1.8, label='модель')
        ax.axvline(cutoff + 0.5, color=GREY, ls=':', lw=1)
        lo, hi = y[cutoff - HISTORY:cutoff + HORIZON].min(), y[cutoff - HISTORY:cutoff + HORIZON].max()
        ax.set(xlim=(cutoff - HISTORY, cutoff + HORIZON), ylim=(lo - 1, hi + 1), xlabel='t', ylabel='y')
        title = f'отсечка {cutoff}'
        if shown:
            ratio = np.abs(truth - fold['y_pred'].to_numpy()[:shown]).mean() / np.abs(truth - y[cutoff - 1]).mean()
            title += f'   ·   открыто {shown} из {HORIZON} шагов   ·   R = {ratio:.2f}'
        ax.set_title(title, fontsize=10)
        ax.legend(loc='upper left', fontsize=8)
        fig.tight_layout()

    animation = FuncAnimation(fig, draw, frames=frames)
    animation.save(FIGURES / 'backtest.gif', writer=PillowWriter(fps=8))
    plt.close(fig)


if __name__ == '__main__':
    main()
