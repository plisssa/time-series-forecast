"""Итоговый прогноз варианта 08 на следующие horizon шагов по всему train."""
import argparse
import csv

import numpy as np

from evaluate import read_series
from models import ensemble

# Выбрано в research/compare.py по среднему R отсечек 1–4 (results/selection.json).
FINAL = ['MLP L', 'kNN L']
GAIN = 1.6


def forecast(y, horizon):
    return ensemble(FINAL, GAIN)(np.asarray(y, dtype=float), horizon)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--horizon', type=int, default=1000)
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error('horizon должен быть положительным')
    t, y = read_series(args.train, 'y')
    prediction = forecast(y, args.horizon)
    with open(args.output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['t', 'y_pred'])
        writer.writerows((t[-1] + h, float(v)) for h, v in enumerate(prediction, start=1))


if __name__ == '__main__':
    main()
