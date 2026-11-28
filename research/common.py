import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from validation import load

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
BLUE, ORANGE, TEAL, GREY = '#2f6fa8', '#d9772b', '#2a9d8f', '#8a8f98'

plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 160, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25})


def series_from_args(description, extra=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--train', default=str(ROOT / 'data' / 'train.csv'))
    if extra:
        extra(parser)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    t, y = load(args.train)
    return args, t, y


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name)
    plt.close(fig)
