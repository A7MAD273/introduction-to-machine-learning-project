"""Project application (CLI).

Run from the project root:
    python main.py analyze                                 # data quality tables + EDA figures
    python main.py train --task regression                 # baseline, tuning, final fit, test, PCA
    python main.py train --task classification             # baseline, tuning, PCA/LDA, final model, test
    python main.py cluster                                 # run clustering (train + save results)
    python main.py cluster --inspect                       # show saved clustering results, no training
    python main.py predict --task regression               # price (ADR) of the sample booking
    python main.py predict --task classification           # will the sample booking be canceled?
    python main.py predict --task classification --json docs/sample_booking.json
    python main.py gui                                     # open the GUI (all tasks)
"""

import argparse
import subprocess
import sys
from pathlib import Path

from src.clustering.pipeline import run_clustering, show_saved_results
from src.inference.predict_classification import predict_cancel
from src.inference.predict_regression import SAMPLE_BOOKING, predict_adr
from src.inference.validate import InvalidBooking, read_booking

ROOT = Path(__file__).resolve().parent

# The scripts each command runs, in order (each step reads the output of the previous one).
STEPS = {
    "analyze": ["src.data.quality", "src.data.eda_plots"],
    "regression": ["src.regression.baseline", "src.regression.tune", "src.regression.final_fit",
                   "src.regression.evaluate", "src.regression.pca_experiment"],
    "classification": ["src.classification.tune", "src.classification.pca_lda",
                       "src.classification.final_model", "src.classification.evaluate"],
}


def run_steps(name):
    """Run the scripts of one command, one after the other."""
    for module in STEPS[name]:
        print(f"\n>>> python -m {module}")
        if subprocess.run([sys.executable, "-m", module], cwd=ROOT).returncode != 0:
            sys.exit(f"{module} failed.")


def predict(task, json_path):
    """Predict for one booking with the saved model (no training)."""
    if json_path:
        booking = read_booking(json_path)
    else:
        booking = {**SAMPLE_BOOKING, "ADR": 100.0}
        print("No --json given: using the sample booking.")

    if task == "regression":
        price, selected = predict_adr(booking)
        print(f"Model: {selected['selected_model']}")
        print(f"Predicted ADR: {price:.2f} per night")
    else:
        probability, label, info = predict_cancel(booking)
        print(f"Model: {info.get('model', '?')}")
        print(f"Prediction: {label} (cancellation probability {probability:.0%})")


def main():
    parser = argparse.ArgumentParser(description="CSE382 City Hotel (H2) project")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("analyze", help="data quality tables and EDA figures")

    train = commands.add_parser("train", help="train, tune and save the models of one task")
    train.add_argument("--task", choices=["regression", "classification", "clustering"], required=True)

    cluster = commands.add_parser("cluster", help="run or show the clustering analysis")
    cluster.add_argument("--inspect", action="store_true", help="show saved results without training")

    pred = commands.add_parser("predict", help="predict for one booking with a saved model")
    pred.add_argument("--task", choices=["regression", "classification"], required=True)
    pred.add_argument("--json", help="JSON file with the booking fields (default: the sample booking)")

    commands.add_parser("gui", help="open the GUI in the browser")

    args = parser.parse_args()

    if args.command == "analyze":
        run_steps("analyze")
    elif args.command == "train":
        if args.task == "clustering":
            run_clustering()
        else:
            run_steps(args.task)
    elif args.command == "cluster":
        if args.inspect:
            show_saved_results()
        else:
            run_clustering()
    elif args.command == "predict":
        try:
            predict(args.task, args.json)
        except InvalidBooking as error:
            sys.exit(str(error))  # the list of problems, no traceback
    elif args.command == "gui":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py")])


if __name__ == "__main__":
    main()
