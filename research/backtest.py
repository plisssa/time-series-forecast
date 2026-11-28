"""Этапы 3–6: прогнозы группы кандидатов на пяти отсечках."""
import time

from models import GROUPS
from research.common import RESULTS, series_from_args
from validation import backtest, fold_scores, summarize


def main():
    args, _, y = series_from_args(__doc__, lambda p: p.add_argument(
        '--group', required=True, choices=sorted(GROUPS)))
    start = time.time()
    predictions = backtest(y, GROUPS[args.group])
    predictions.to_csv(RESULTS / f'backtest_{args.group}.csv', index=False)
    print(summarize(fold_scores(predictions, y)).round(3).to_string())
    print(f'{time.time() - start:.0f} с')


if __name__ == '__main__':
    main()
