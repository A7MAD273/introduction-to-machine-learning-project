"""Project application (CLI).

Run from the project root:
    python main.py cluster            # run clustering (train + save results)
    python main.py cluster --inspect  # show saved clustering results, no training

Regression and classification commands will be added in Milestone 2.
"""

import argparse

from src.clustering.pipeline import run_clustering, show_saved_results


def main():
    parser = argparse.ArgumentParser(description="CSE382 City Hotel (H2) project")
    commands = parser.add_subparsers(dest="command", required=True)

    cluster = commands.add_parser("cluster", help="run or show the clustering analysis")
    cluster.add_argument("--inspect", action="store_true", help="show saved results without training")

    args = parser.parse_args()

    if args.command == "cluster":
        if args.inspect:
            show_saved_results()
        else:
            run_clustering()


if __name__ == "__main__":
    main()