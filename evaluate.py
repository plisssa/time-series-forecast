"""Одинаковая открытая формула для локальной и закрытой проверки. Python >= 3.10."""
import argparse
import csv
import json
import math
from pathlib import Path


def read_series(path, value_column):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['t', value_column]:
            raise ValueError(f'{path}: нужны ровно столбцы t,{value_column}')
        rows = list(reader)
    if not rows:
        raise ValueError(f'{path}: пустой файл')
    times, values = [], []
    for row in rows:
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f'{path}: неверное число полей')
        t, value = int(row['t']), float(row[value_column])
        if not math.isfinite(value):
            raise ValueError(f'{path}: NaN/Infinity запрещены')
        times.append(t)
        values.append(value)
    if times != list(range(times[0], times[0] + len(times))):
        raise ValueError(f'{path}: t должны идти подряд, без дублей и перестановок')
    return times, values


def score(train, truth, predictions):
    if len(train) < 2 or not truth or len(truth) != len(predictions):
        raise ValueError('Неверные длины рядов')
    if not all(math.isfinite(x) for x in [*train, *truth, *predictions]):
        raise ValueError('Все значения должны быть конечными')
    n = len(truth)
    mae = math.fsum(abs(a-b) for a, b in zip(truth, predictions))/n
    rmse = math.hypot(*(a-b for a, b in zip(truth, predictions))) / math.sqrt(n)
    naive_mae = math.fsum(abs(a-train[-1]) for a in truth)/n
    scale = math.fsum(abs(a-b) for a, b in zip(train[1:], train[:-1]))/(len(train)-1)
    epsilon = 1e-12 * max(1., math.fsum(abs(x) for x in train)/len(train))
    relative_mae = mae / max(naive_mae, epsilon)
    points = 70. * max(0., 1. - 0.3 * relative_mae)
    output = dict(MAE=mae, RMSE=rmse, MASE=mae/max(scale, epsilon),
                  naive_MAE=naive_mae, relative_MAE=relative_mae,
                  forecast_points_70=points, epsilon=epsilon)
    if not all(math.isfinite(x) for x in output.values()):
        raise ValueError('Числовое переполнение: проверьте величины прогнозов')
    return output


def evaluate(train_path, truth_path, prediction_path, horizon=1000):
    tt, train = read_series(train_path, 'y')
    tv, truth = read_series(truth_path, 'y')
    tp, pred = read_series(prediction_path, 'y_pred')
    expected = list(range(tt[-1]+1, tt[-1]+horizon+1))
    if tt[0] != 1 or tv != expected or tp != expected:
        raise ValueError(f'Нужен полный прогноз следующих {horizon} шагов после train; неверные t или длина')
    return score(train, truth, pred)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True)
    parser.add_argument('--truth', required=True)
    parser.add_argument('--pred', required=True)
    parser.add_argument('--output', help='Необязательный путь для JSON с метриками')
    args = parser.parse_args()
    try:
        result = evaluate(args.train, args.truth, args.pred)
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            Path(args.output).write_text(payload+'\n', encoding='utf-8')
        print(payload)
    except (ValueError, OverflowError, OSError) as exc:
        parser.exit(2, f'Ошибка проверки: {exc}\n')


if __name__ == '__main__':
    main()
