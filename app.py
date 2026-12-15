"""City Hotel (H2) — project GUI.

Run from the project root:
    python -m streamlit run app.py

Pages:
    Predict a booking   one booking in -> price (ADR), cancellation, customer group (real time)
    Dataset & EDA       data size, cleaning, quality tables, EDA figures
    Regression          baseline vs tuned, tuning, PCA, test result of the selected model
    Classification      baseline vs tuned, tuning, PCA/LDA, test result of the selected model
    Clustering          untuned vs tuned, tuning, final model, groups, figures
    Train / load models which saved models exist, and buttons to train them again

Only saved models are used for predictions (no training when the app starts).
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.data.load_data import load_raw_data
from src.features.selection import CLASSIFICATION_FEATURES, CLUSTERING_FEATURES, REGRESSION_FEATURES
from src.preprocessing.pipeline import load_prepared_data

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
OUTPUTS = ROOT / "outputs"
ARTIFACTS = ROOT / "artifacts"

REGRESSION_SELECTED = OUTPUTS / "regression_selected.json"
CLASSIFICATION_MODEL = ARTIFACTS / "classification_model.joblib"
CLASSIFICATION_INFO = ARTIFACTS / "classification_model_info.json"
CLUSTERING_DIR = ARTIFACTS / "clustering"

# Names of the K-Means groups (report, section 3.13). The seed is fixed, so the numbers stay the same.
GROUP_NAMES = {
    0: "Typical bookings",
    1: "Long stays",
    2: "Early planners",
    3: "Solo travellers",
    4: "Higher price (bigger groups / families)",
}

st.set_page_config(page_title="City Hotel ML", layout="wide")


# ----------------------------------------------------------------------------------------
# Loading (cached, so the app stays fast)
# ----------------------------------------------------------------------------------------

@st.cache_data
def load_data():
    """The cleaned bookings (same data the models were trained on)."""
    return load_prepared_data()


@st.cache_data
def read_table(path):
    return pd.read_csv(path) if Path(path).exists() else None


@st.cache_resource
def load_regression_model():
    if not REGRESSION_SELECTED.exists():
        return None, None
    selected = json.loads(REGRESSION_SELECTED.read_text(encoding="utf-8"))
    path = ROOT / selected["artifact"].replace("\\", "/")  # path may be saved with Windows "\"
    if not path.exists():
        return None, None
    return joblib.load(path), selected


@st.cache_resource
def load_classification_model():
    if not CLASSIFICATION_MODEL.exists():
        return None, None
    info = json.loads(CLASSIFICATION_INFO.read_text()) if CLASSIFICATION_INFO.exists() else {}
    return joblib.load(CLASSIFICATION_MODEL), info


@st.cache_resource
def load_clustering_model():
    files = ["preprocessor", "pca", "kmeans_tuned", "best_model"]
    if not all((CLUSTERING_DIR / f"{f}.joblib").exists() for f in files):
        return None
    return {f: joblib.load(CLUSTERING_DIR / f"{f}.joblib") for f in files}


def show_table(title, path):
    table = read_table(path)
    st.markdown(f"**{title}**")
    if table is None:
        st.info(f"Not found: `{Path(path).relative_to(ROOT)}`")
    else:
        st.dataframe(table, width="stretch", hide_index=True)


def show_figure(path, caption=None):
    if Path(path).exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Not found: `{Path(path).relative_to(ROOT)}`")


# ----------------------------------------------------------------------------------------
# Page 1: predict one booking (real time)
# ----------------------------------------------------------------------------------------

DEFAULT_BOOKING = json.loads((ROOT / "docs" / "sample_booking.json").read_text(encoding="utf-8"))
DEFAULT_BOOKING["ADR"] = 100.0

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# Number inputs: field -> (label, smallest, largest)
NUMBERS = {
    "LeadTime": ("Lead time (days booked in advance)", 0, 700),
    "ArrivalDateDayOfMonth": ("Arrival day of month", 1, 31),
    "ArrivalDateWeekNumber": ("Arrival week number", 1, 53),
    "StaysInWeekendNights": ("Weekend nights", 0, 20),
    "StaysInWeekNights": ("Week nights", 0, 50),
    "Adults": ("Adults", 0, 10),
    "Children": ("Children", 0, 10),
    "Babies": ("Babies", 0, 10),
    "PreviousCancellations": ("Previous cancellations", 0, 50),
    "PreviousBookingsNotCanceled": ("Previous bookings not canceled", 0, 100),
    "DaysInWaitingList": ("Days in waiting list", 0, 400),
}
# Yes/no inputs: field -> label
CHECKBOXES = {"IsRepeatedGuest": "Repeated guest", "HasCompany": "Booked through a company"}


def set_booking(booking, actual=None):
    """Show a booking in the form: every input reads its value from st.session_state["in_<field>"]."""
    for key, value in booking.items():
        missing = pd.isna(value)
        if key in CHECKBOXES:
            value = bool(value)
        elif key == "ADR":
            value = float(value)
        elif key in NUMBERS:
            _, low, high = NUMBERS[key]
            value = 0 if missing else int(min(max(value, low), high))
        else:
            value = "None" if missing else str(value)  # Agent is empty when there was no agent
        st.session_state[f"in_{key}"] = value
    st.session_state.actual = actual  # true ADR / IsCanceled, only for test-set bookings


def booking_form(df):
    """Inputs for one booking. Every change re-runs the predictions at once."""
    if "in_LeadTime" not in st.session_state:
        set_booking(DEFAULT_BOOKING)

    c1, c2 = st.columns(2)
    if c1.button("Load a random booking from the test set"):
        from src.data.split import split_data
        _, test = split_data(df, stratify_col="IsCanceled")
        row = test.sample(1).iloc[0]
        set_booking({c: row[c] for c in REGRESSION_FEATURES + ["ADR"]},
                    {"ADR": row["ADR"], "IsCanceled": row["IsCanceled"]})
        st.rerun()
    if c2.button("Reset to the sample booking"):
        set_booking(DEFAULT_BOOKING)
        st.rerun()

    agents = ["None"] + df["Agent"].dropna().value_counts().index.tolist()
    choices = {
        "ArrivalDateMonth": ("Arrival month", MONTHS),
        "Meal": ("Meal", ["BB", "HB", "FB", "SC"]),
        "ReservedRoomType": ("Reserved room type", ["A", "B", "C", "D", "E", "F", "G"]),
        "Agent": ("Agent (ID)", agents),
        "MarketSegment": ("Market segment", ["Online TA", "Offline TA/TO", "Direct", "Groups",
                                             "Corporate", "Complementary", "Aviation", "Undefined"]),
        "DepositType": ("Deposit type", ["No Deposit", "Non Refund", "Refundable"]),
        "CustomerType": ("Customer type", ["Transient", "Transient-Party", "Contract", "Group"]),
    }

    def field(key):
        """One input. Its value lives in st.session_state["in_<key>"]."""
        if key in NUMBERS:
            label, low, high = NUMBERS[key]
            return st.number_input(label, low, high, step=1, key=f"in_{key}")
        if key in CHECKBOXES:
            return int(st.checkbox(CHECKBOXES[key], key=f"in_{key}"))
        label, options = choices[key]
        return st.selectbox(label, options, key=f"in_{key}")

    layout = {
        "Dates and stay": [["ArrivalDateMonth", "LeadTime"],
                           ["ArrivalDateDayOfMonth", "StaysInWeekendNights"],
                           ["ArrivalDateWeekNumber", "StaysInWeekNights"]],
        "Guests": [["Adults", "IsRepeatedGuest"],
                   ["Children", "PreviousCancellations"],
                   ["Babies", "PreviousBookingsNotCanceled"]],
        "Booking details": [["Meal", "ReservedRoomType", "Agent"],
                            ["MarketSegment", "DepositType", "HasCompany"],
                            ["CustomerType", "DaysInWaitingList"]],
    }
    new = {}
    for title, columns in layout.items():
        st.markdown(f"**{title}**")
        for col, keys in zip(st.columns(3), columns):
            with col:
                for key in keys:
                    new[key] = field(key)
    new["ADR"] = st.number_input("Price per night (ADR)", 0.0, 600.0, step=5.0, key="in_ADR",
                                 help="Needed for the cancellation and customer-group predictions.")
    return new


def page_predict():
    st.header("Predict a booking (real time)")
    st.caption("Enter one booking. The three predictions update as soon as any field changes.")
    df = load_data()

    left, right = st.columns([3, 2], gap="large")
    with left:
        booking = booking_form(df)
    row = pd.DataFrame([booking])

    with right:
        start = time.perf_counter()
        actual = st.session_state.get("actual")

        # 1) Regression: price per night
        st.subheader("1. Price per night (ADR)")
        reg_model, reg_info = load_regression_model()
        if reg_model is None:
            st.warning("No saved regression model. Go to 'Train / load models'.")
        else:
            adr = float(reg_model.predict(row[REGRESSION_FEATURES])[0])
            st.metric("Predicted ADR", f"{adr:,.2f}",
                      delta=None if actual is None else f"actual {actual['ADR']:,.2f}", delta_color="off")
            st.caption(f"Model: {reg_info['selected_model']} — {reg_info['criterion']}")

        # 2) Classification: will it be canceled?
        st.subheader("2. Will the booking be canceled?")
        clf_model, clf_info = load_classification_model()
        if clf_model is None:
            st.warning("No saved classification model. Go to 'Train / load models'.")
        else:
            prob = float(clf_model.predict_proba(row[CLASSIFICATION_FEATURES])[0, 1])
            label = "Canceled" if prob >= 0.5 else "Not canceled"
            st.metric("Prediction", label,
                      delta=None if actual is None else "actual " + ("Canceled" if actual["IsCanceled"] else "Not canceled"),
                      delta_color="off")
            st.progress(prob, text=f"Cancellation probability: {prob:.0%} (threshold 50%)")
            st.caption(f"Model: {clf_info.get('model', '?')} — {clf_info.get('selection', '')}")

        # 3) Clustering: which customer group?
        st.subheader("3. Customer group")
        clu = load_clustering_model()
        if clu is None:
            st.warning("No saved clustering model. Go to 'Train / load models'.")
        else:
            X = clu["pca"].transform(clu["preprocessor"].transform(row[CLUSTERING_FEATURES]))
            group = int(clu["kmeans_tuned"].predict(X)[0])
            st.metric("Group", f"{group}: {GROUP_NAMES.get(group, '')}")
            profiles = read_table(TABLES / "clustering_cluster_profiles.csv")
            if profiles is not None:
                st.caption("Average booking in this group:")
                st.dataframe(profiles[profiles["cluster"] == group], hide_index=True, width="stretch")

        st.caption(f"All predictions took {(time.perf_counter() - start) * 1000:.0f} ms (saved models, no training).")


# ----------------------------------------------------------------------------------------
# Page 2: dataset and EDA
# ----------------------------------------------------------------------------------------

def page_data():
    st.header("Dataset & EDA")
    raw = load_raw_data()
    df = load_data()
    a, b, c = st.columns(3)
    a.metric("Raw bookings (H2.csv)", f"{len(raw):,}", f"{raw.shape[1]} columns", delta_color="off")
    b.metric("After cleaning", f"{len(df):,}", f"{len(raw) - len(df):,} removed", delta_color="off")
    c.metric("Canceled (after cleaning)", f"{df['IsCanceled'].mean():.1%}")
    st.caption("Cleaning removed duplicates, bookings with no guests or no nights, and ADR above 1000.")

    st.subheader("Data quality")
    for name in ["missing_values", "column_types", "duplicates", "unusual_values", "cardinality",
                 "skew_and_outliers", "summary_statistics"]:
        with st.expander(name.replace("_", " ").capitalize()):
            show_table(name, TABLES / f"{name}.csv")

    st.subheader("EDA figures")
    column = st.selectbox("Column", raw.columns.tolist())
    for kind in ["categorical", "numeric", "correlations"]:
        path = FIGURES / f"{column}_{kind}.png"
        if path.exists():
            show_figure(path, kind)

    st.subheader("First rows")
    st.dataframe(df.head(20), width="stretch")


# ----------------------------------------------------------------------------------------
# Page 3: regression results
# ----------------------------------------------------------------------------------------

def page_regression():
    st.header("Regression — predict ADR (price per night)")
    model, selected = load_regression_model()
    if selected:
        st.success(f"Selected model: **{selected['selected_model']}** — {selected['criterion']} "
                   f"(CV MAE {selected['tuned_cv_mae']:.2f})")
        with st.expander("Best hyperparameters"):
            st.json(selected["best_params"])

    show_table("Baseline (untuned), 3-fold CV on train", OUTPUTS / "regression_baseline.csv")
    show_table("Tuning (RandomizedSearchCV): baseline vs tuned CV MAE", OUTPUTS / "regression_tuning.csv")
    show_table("PCA experiment (CV on train)", OUTPUTS / "regression_pca.csv")
    show_table("Final test set", OUTPUTS / "regression_final_test.csv")

    a, b = st.columns(2)
    with a:
        show_figure(FIGURES / "regression_pred_vs_actual.png", "Predicted vs actual (test)")
        show_figure(FIGURES / "regression_pca_variance.png", "PCA explained variance")
    with b:
        show_figure(FIGURES / "regression_residuals.png", "Residuals (test)")
        show_figure(FIGURES / "regression_feature_importance.png", "Top features")


# ----------------------------------------------------------------------------------------
# Page 4: classification results
# ----------------------------------------------------------------------------------------

def page_classification():
    st.header("Classification — predict IsCanceled")
    _, info = load_classification_model()
    if info:
        st.success(f"Selected model: **{info['model']}** — {info['selection']}")
        with st.expander("Best hyperparameters and test scores"):
            st.write(info.get("params"))
            st.json(info.get("test_scores", {}))

    show_table("Baseline (untuned), 5-fold stratified CV on train", TABLES / "classification_baseline_cv.csv")
    show_table("Tuned (GridSearchCV, best F1)", TABLES / "classification_tuned_cv.csv")
    show_table("Original vs PCA vs LDA features (CV on train)", TABLES / "classification_pca_lda_cv.csv")
    show_table("Selected model: CV vs test", TABLES / "classification_test_results.csv")

    show_figure(FIGURES / "classification_test_results.png", "Confusion matrix, ROC and precision-recall (test)")
    show_figure(FIGURES / "classification_pca_variance.png", "PCA explained variance")


# ----------------------------------------------------------------------------------------
# Page 5: clustering results
# ----------------------------------------------------------------------------------------

def page_clustering():
    st.header("Clustering — customer groups")
    clu = load_clustering_model()
    if clu:
        best = clu["best_model"]
        st.success(f"Selected model: **{best['best']}** {best['params']} — best in at least 2 of the 3 measures")

    show_table("Untuned vs tuned (all 3 algorithms)", TABLES / "clustering_baseline_vs_tuned.csv")
    profiles = read_table(TABLES / "clustering_cluster_profiles.csv")
    if profiles is not None:
        st.markdown("**The groups of the selected model** (post_hoc columns were not used to build them)")
        profiles.insert(1, "name", profiles["cluster"].map(GROUP_NAMES))
        st.dataframe(profiles, width="stretch", hide_index=True)

    with st.expander("Tuning results"):
        for name in ["kmeans", "agglomerative", "dbscan"]:
            show_table(name, TABLES / f"clustering_{name}_tuning.csv")
    with st.expander("Feature choice test (15 -> 12 -> 10 features)"):
        show_table("feature test", TABLES / "clustering_feature_test.csv")
    with st.expander("PCA information per component"):
        show_table("PCA", TABLES / "clustering_pca_variance.csv")

    st.subheader("Figures")
    figures = {
        "K-Means: Silhouette and elbow for each k": "clustering_kmeans_k.png",
        "Tuned clusters on 2 PCA axes (5,000 bookings)": "clustering_pca_2d.png",
        "LDA projection of all bookings": "clustering_lda_2d.png",
        "Dendrogram (5,000 bookings)": "clustering_dendrogram.png",
        "BIRCH dendrogram (all bookings)": "clustering_dendrogram_birch.png",
        "DBSCAN k-distance plot": "clustering_dbscan_k_distance.png",
        "PCA information per component": "clustering_pca_variance.png",
    }
    choice = st.selectbox("Figure", list(figures))
    show_figure(FIGURES / figures[choice], choice)


# ----------------------------------------------------------------------------------------
# Page 6: train or load models
# ----------------------------------------------------------------------------------------

TRAIN_STEPS = {
    "Regression: final models from the saved best settings (about 20 s)": ["src.regression.final_fit"],
    "Classification: final model from the saved best settings (about 30 s)": ["src.classification.final_model"],
    "Regression: full baseline + tuning + final fit (several minutes)":
        ["src.regression.baseline", "src.regression.tune", "src.regression.final_fit"],
    "Classification: full baseline + tuning + final model (about 20 min)":
        ["src.classification.models", "src.classification.final_model"],
}


def page_train():
    st.header("Train / load models")
    st.markdown("The app only **loads** saved models. Train here if a model is missing.")

    status = {
        "Regression model": load_regression_model()[0] is not None,
        "Classification model": CLASSIFICATION_MODEL.exists(),
        "Clustering models": load_clustering_model() is not None,
    }
    for name, ok in status.items():
        st.write(("✅ " if ok else "❌ ") + name + (" — loaded" if ok else " — missing"))

    st.subheader("Train")
    step = st.selectbox("What to train", list(TRAIN_STEPS))
    if st.button("Start"):
        for module in TRAIN_STEPS[step]:
            with st.spinner(f"Running python -m {module} ..."):
                result = subprocess.run([sys.executable, "-m", module], cwd=ROOT,
                                        capture_output=True, text=True)
            st.code((result.stdout + result.stderr)[-3000:] or "(no output)")
            if result.returncode != 0:
                st.error(f"{module} failed.")
                break
        st.cache_resource.clear()
        st.cache_data.clear()
        st.success("Done. Saved models were reloaded.")

    st.info("Clustering (all 3 algorithms on all bookings) needs about 25 GB RAM, so it is run on "
            "Google Colab with `python main.py cluster`. Its saved models are in `artifacts/clustering`.")


# ----------------------------------------------------------------------------------------

PAGES = {
    "Predict a booking": page_predict,
    "Dataset & EDA": page_data,
    "Regression": page_regression,
    "Classification": page_classification,
    "Clustering": page_clustering,
    "Train / load models": page_train,
}

st.sidebar.title("City Hotel (H2)")
page = st.sidebar.radio("Page", list(PAGES))
PAGES[page]()
