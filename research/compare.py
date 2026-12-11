"""Сравнение кандидатов: ансамбли, выбор модели, ablation и устойчивость по отсечкам."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import FEATURE_SETS
from models import GROUPS, SMOOTHING_ALPHA
from research.common import BLUE, GREY, ORANGE, RESULTS, TEAL, save, series_from_args
from validation import CUTOFFS, TUNING_FOLDS, fold_scores, summarize

FAMILIES = ('Ridge', 'RF', 'HGB', 'MLP', 'kNN')
STRATEGY = {'Ridge': 'multi-output', 'RF': 'multi-output', 'HGB': 'direct', 'MLP': 'multi-output',
            'kNN': 'multi-output'}
GAINS = (1.2, 1.4, 1.6, 1.8, 2.0)
CALIBRATED = 5


def ensembles(summary):
    """Правила составов зафиксированы заранее; ранжирование только по отсечкам 1–4."""
    best = lambda names: summary.loc[summary.index.isin(names)].index[0]
    ml = list(GROUPS['ml'])
    family_best = [best([m for m in ml if m.split()[0] == f]) for f in FAMILIES]
    return {
        'Ансамбль: лучшие по группам': [best(list(g)) for g in GROUPS.values()],
        'Ансамбль: лучшие ML-семейства': family_best,
        'Ансамбль: два лучших ML-семейства': [m for m in summary.index if m in family_best][:2],
        'Ансамбль: топ-3': list(summary.index[:3]),
    }


def calibrate(predictions, summary, y):
    """Усиление приращения y(T) + gain·(ŷ − y(T)) для пяти лучших кандидатов."""
    parts, gains = [], {}
    for name in summary.index[:CALIBRATED]:
        g = predictions[predictions['model'] == name]
        last = y[g['origin'].to_numpy() - 1]
        for gain in GAINS:
            label = f'{name} ×{gain}'
            parts.append(g.assign(model=label, y_pred=last + gain * (g['y_pred'].to_numpy() - last)))
            gains[label] = (name, gain)
    return pd.concat([predictions, *parts], ignore_index=True), gains


def short_name(name, members, gains):
    """Подпись для графиков: состав и усиление вместо длинного имени правила."""
    if name not in gains:
        return name
    base, gain = gains[name]
    return ' + '.join(members.get(base, [base])) + f' ×{gain}'


def gain_table(summary, gains):
    cell = lambda m: f"{summary.loc[m, 'R_mean']:.3f} / {summary.loc[m, 'R_fold5']:.3f}"
    bases = dict.fromkeys(name for name, _ in gains.values())
    rows = [{'Модель': b, '×1.0': cell(b), **{f'×{g}': cell(f'{b} ×{g}') for g in GAINS}} for b in bases]
    return pd.DataFrame(rows)


def add_ensembles(predictions, members):
    wide = predictions.pivot_table(index=['origin', 't', 'y_true'], columns='model', values='y_pred')
    parts = [wide[names].mean(axis=1).rename('y_pred').reset_index().assign(model=name)
             for name, names in members.items()]
    return pd.concat([predictions, *parts], ignore_index=True)[predictions.columns]


def stability(scores):
    ranks = scores.pivot(index='model', columns='origin', values='R').rank()
    corr = ranks.corr(method='spearman').values[np.triu_indices(len(CUTOFFS), 1)]
    table = scores.groupby('model')['R'].agg(['mean', 'std', 'min', 'max'])
    table['ранг min–max'] = ranks.min(axis=1).astype(int).astype(str) + '–' + ranks.max(axis=1).astype(int).astype(str)
    return table.sort_values('mean'), float(np.mean(corr))


def ablation(summary):
    rows = [(f'{f} {k}', f, k, STRATEGY[f]) for f in FAMILIES for k in FEATURE_SETS]
    rows += [(f'{f} recursive L', f, 'L', 'recursive') for f in ('Ridge', 'HGB')]
    table = pd.DataFrame(rows, columns=['model', 'Семейство', 'Признаки', 'Стратегия'])
    return table.join(summary[['R_mean', 'R_std', 'R_fold5']], on='model')


def smoothing(summary):
    """Исходный ряд против причинного EWMA на входе тех же моделей."""
    pairs = [('Naive', f'EWMA α={SMOOTHING_ALPHA}'), ('Ridge L', 'Ridge L EWMA'), ('MLP L', 'MLP L EWMA')]
    return pd.DataFrame([{'Модель': raw, 'R 1–4: исходный': summary.loc[raw, 'R_mean'],
                          'R 1–4: EWMA': summary.loc[ewm, 'R_mean'], 'R 5: исходный': summary.loc[raw, 'R_fold5'],
                          'R 5: EWMA': summary.loc[ewm, 'R_fold5']} for raw, ewm in pairs])


def plot_heatmap(scores, order, label):
    r = scores.pivot(index='model', columns='origin', values='R').loc[list(order)]
    r.index = [label(m) for m in r.index]
    r['среднее 1–4'] = r[list(TUNING_FOLDS)].mean(axis=1)
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(r) + 1))
    ax.imshow(np.clip(r.values, 0.4, 1.6), cmap='RdYlGn_r', vmin=0.4, vmax=1.6, aspect='auto')
    for (i, j), v in np.ndenumerate(r.values):
        ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7)
    ax.set_xticks(range(r.shape[1]), [f'отсечка {i + 1}' for i in range(5)] + ['среднее 1–4'], fontsize=8)
    ax.set_yticks(range(len(r)), r.index, fontsize=8)
    ax.grid(False)
    save(fig, 'models_R.png')


def plot_ablation(table):
    t = table[table['Стратегия'] != 'recursive']
    fig, ax = plt.subplots(figsize=(7, 3))
    width = 0.27
    for k, (fs, color) in enumerate(zip(FEATURE_SETS, (BLUE, TEAL, ORANGE))):
        part = t[t['Признаки'] == fs]
        ax.bar(np.arange(len(FAMILIES)) + (k - 1) * width, part['R_mean'], width,
               yerr=part['R_std'], color=color, label=fs, capsize=2)
    ax.axhline(1, color=GREY, ls='--', lw=1)
    ax.set_xticks(range(len(FAMILIES)), FAMILIES)
    ax.set_ylabel('среднее R, отсечки 1–4')
    ax.legend(title='признаки', fontsize=8)
    save(fig, 'ablation.png')


def plot_folds(y, predictions, final):
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.8), sharey=True)
    for ax, cutoff in zip(axes, CUTOFFS):
        g = predictions[(predictions['origin'] == cutoff)]
        hist = np.arange(cutoff - 1500, cutoff)
        ax.plot(hist + 1, y[hist], color=GREY, lw=0.6)
        fold = g[g['model'] == final]
        ax.plot(fold['t'], fold['y_true'], color=BLUE, lw=0.6, label='факт')
        ax.plot(fold['t'], fold['y_pred'], color=ORANGE, lw=1.5, label='выбранная модель')
        ax.plot(fold['t'], np.full(len(fold), y[cutoff - 1]), color=TEAL, ls='--', lw=1, label='naive')
        ax.set_title(f'отсечка {cutoff}', fontsize=9)
    axes[0].legend(fontsize=7)
    save(fig, 'folds.png')


def plot_horizon(predictions, names, label):
    tuning = predictions[predictions['origin'].isin(TUNING_FOLDS)].copy()
    tuning['bin'] = ((tuning['t'] - tuning['origin'] - 1) // 100) * 100 + 100
    tuning['ae'] = (tuning['y_true'] - tuning['y_pred']).abs()
    mae = tuning[tuning['model'].isin(names)].pivot_table(index='bin', columns='model', values='ae')
    fig, ax = plt.subplots(figsize=(7, 3))
    for name, color in zip(names, (GREY, TEAL, BLUE, ORANGE)):
        ax.plot(mae.index, mae[name], marker='o', ms=3, color=color, label=label(name))
    ax.set(xlabel='горизонт h (конец интервала из 100 шагов)', ylabel='MAE, отсечки 1–4')
    ax.legend(fontsize=8)
    save(fig, 'horizon.png')


def main():
    _, _, y = series_from_args(__doc__)
    predictions = pd.concat([pd.read_csv(RESULTS / f'backtest_{g}.csv') for g in GROUPS], ignore_index=True)
    members = ensembles(summarize(fold_scores(predictions, y)))
    predictions = add_ensembles(predictions, members)
    predictions, gains = calibrate(predictions, summarize(fold_scores(predictions, y)), y)
    scores = fold_scores(predictions, y)
    summary = summarize(scores)
    final = summary.index[0]
    base, gain = gains.get(final, (final, 1.0))
    shown = [m for m in summary.index if m not in gains or m == final]

    predictions.to_csv(RESULTS.parent / 'validation_predictions.csv', index=False, float_format='%.6f')
    scores.to_csv(RESULTS / 'scores_by_fold.csv', index=False)
    summary.to_csv(RESULTS / 'summary.csv')
    stab, rank_corr = stability(scores[scores['model'].isin(shown)])
    stab.to_csv(RESULTS / 'stability.csv')
    abl = ablation(summary)
    abl.to_csv(RESULTS / 'ablation.csv', index=False)
    smoothing(summary).to_csv(RESULTS / 'smoothing.csv', index=False)
    gain_table(summary, gains).to_csv(RESULTS / 'gains.csv', index=False)
    selection = {'model': final, 'components': members.get(base, [base]), 'gain': gain,
                 'ensembles': members, 'rank_spearman_mean': rank_corr}
    (RESULTS / 'selection.json').write_text(json.dumps(selection, ensure_ascii=False, indent=2))

    label = lambda m: short_name(m, members, gains)
    plot_heatmap(scores, shown[:22], label)
    plot_ablation(abl)
    plot_folds(y, predictions, final)
    plot_horizon(predictions, ['Naive', 'Drift', 'MLP L', final], label)
    print(summary.round(3).to_string())
    print(abl.round(3).to_string(index=False))
    print(stab.round(3).head(12).to_string())
    print(json.dumps(selection, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
