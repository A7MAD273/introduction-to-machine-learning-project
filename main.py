"""Project application (CLI).

Run from the project root:
    python main.py cluster                                 # run clustering (train + save results)
    python main.py cluster --inspect                       # show saved clustering results, no training
    python main.py predict --task regression               # price (ADR) of the sample booking
    python main.py predict --task classification           # will the sample booking be canceled?
    python main.py predict --task classification --json docs/sample_booking.json
    python main.py gui                                     # open the GUI (all tasks)
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.clustering.pipeline import run_clustering, show_saved_results
from src.inference.predict_classification import predict_cancel
from src.inference.predict_regression import SAMPLE_BOOKING, predict_adr

ROOT = Path(__file__).resolve().parent


def predict(task, json_path):
    """Predict for one booking with the saved model (no training)."""
    if json_path:
        booking = json.loads(Path(json_path).read_text(encoding="utf-8"))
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

    cluster = commands.add_parser("cluster", help="run or show the clustering analysis")
    cluster.add_argument("--inspect", action="store_true", help="show saved results without training")

    pred = commands.add_parser("predict", help="predict for one booking with a saved model")
    pred.add_argument("--task", choices=["regression", "classification"], required=True)
    pred.add_argument("--json", help="JSON file with the booking fields (default: the sample booking)")

    commands.add_parser("gui", help="open the GUI in the browser")

    args = parser.parse_args()

    if args.command == "cluster":
        if args.inspect:
            show_saved_results()
        else:
            run_clustering()
    elif args.command == "predict":
        predict(args.task, args.json)
    elif args.command == "gui":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py")])


if __name__ == "__main__":
    main()
