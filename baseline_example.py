"""Пример интерфейса решения: прогноз последним известным значением, без обучения."""
import argparse
import csv
from evaluate import read_series


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--horizon', type=int, default=1000)
    a = p.parse_args()
    if a.horizon < 1:
        p.error('horizon должен быть положительным')
    t, y = read_series(a.train, 'y')
    with open(a.output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['t', 'y_pred'])
        writer.writerows((t[-1]+h, y[-1]) for h in range(1, a.horizon+1))


if __name__ == '__main__':
    main()
