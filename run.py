"""Command-line entry point for the momentum strategy.

    python run.py                   full walk-forward report for AAPL
    python run.py SPY               same report for another ticker
    python run.py --universe        walk-forward + ablation across the whole UNIVERSE
    python run.py --compare-regime  the REGIME_VARIANTS through the walk-forward on the UNIVERSE
    python run.py --compare-stop    the STOP_WIDTH_VARIANTS through the walk-forward on the UNIVERSE
"""

import sys

import matplotlib.pyplot as plt

from momentum.experiments import (REGIME_VARIANTS, STOP_WIDTH_VARIANTS, single_ticker_report,
                                  universe_report, variant_report)


def main(args):
    if args and args[0] == "--universe":
        universe_report()
    elif args and args[0] == "--compare-regime":
        variant_report(REGIME_VARIANTS, label = "regime")
    elif args and args[0] == "--compare-stop":
        variant_report(STOP_WIDTH_VARIANTS, label = "stop_width")
    else:
        single_ticker_report(args[0] if args else "AAPL")
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])
