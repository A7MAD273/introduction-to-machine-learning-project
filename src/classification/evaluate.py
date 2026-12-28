"""Step 4 of classification: every model, untuned and tuned, on the test set.

The deployed model was already chosen on CV (final_model.py). This table is only for the
final comparison, like src/regression/evaluate.py: nothing is chosen or re-tuned with it.
"""

import time

import pandas as pd
from sklearn.base import clone

from src.classification.data import get_classification_data
from src.classification.final_model import choose_model
from src.classification.metrics import test_scores
from src.classification.models import BASELINE_MODELS, TABLES_DIR, build_pipeline, tuned_models

if __name__ == "__main__":
    pd.set_option("display.width", 200)
    X_train, X_test, y_train, y_test = get_classification_data()
    selected, _ = choose_model()
    tuned = tuned_models()

    rows = []
    for name in BASELINE_MODELS:
        for config, model in [("baseline", BASELINE_MODELS[name]), ("tuned", tuned[name])]:
            pipeline = build_pipeline(clone(model), X_train)
            start = time.time()
            pipeline.fit(X_train, y_train)  # learns from the train set only
            fit_time = time.time() - start
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            rows.append({"model": name, "config": config,
                         **test_scores(y_test, pipeline.predict(X_test), y_prob),
                         "fit_time_sec": fit_time,
                         "selected": name == selected and config == "tuned"})

    table = pd.DataFrame(rows).round(4)
    table.to_csv(TABLES_DIR / "classification_test_all_models.csv", index=False)
    print(table.to_string(index=False))
    print("Saved -> outputs/tables/classification_test_all_models.csv")
