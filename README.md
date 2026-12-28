# City Hotel Booking Demand: Regression, Classification, and Clustering

CSE382 – Introduction to Machine Learning, end-to-end project using the City Hotel (H2) dataset.

## Team 

| Name | Student ID | GitHub username | Task |
|------|------------|-----------------|------|
| Ahmed Khaled Mohamed Abdullfatah Elraiany | 23p0364 | A7MAD273 | Classification, Clustering |
| Tervina Samir Bishay Fahem | 23p0363 | Tervinasamir65 | Clustering |
| Omar Kashef Ibrahim Said Labeb | 23P0298 | omarkashef2005-prog | Classification (with Mohamed Ashraf) |
| Mohamed Ashraf Salem Handok | 23p0377 | m7md19006-eng | Classification (with Omar Kashef) |
| Mahmoud Adel Kamal Essa | 23p0421 | Mahmoud-Adel793 | Regression |
| Juliana Hany Saad El Deen Waheeb | 23p0267 | julianasaad77-cyber | Regression |

## Repository

- GitHub: https://github.com/A7MAD273/introduction-to-machine-learning-project
- Submitted commit SHA: 3e475f868f77a6c5e7d33816615d11bc9f2fb43e

## Setup

Requires Python 3.11.

**Windows**

```
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

**Mac / Linux**

```
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

## Data

`data/H2.csv` (City Hotel, 79,330 bookings × 31 columns) is included.

- Direct download: https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv
- Dataset article: https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/
- Column names in the code are the exact source labels of the dataset (no renaming).

## Report

- `docs/milestone2_report.md` (and `docs/milestone2_report.pdf`): data, leakage audit, regression, classification,
  clustering, model comparison, application, input validation, reproduction commands, team contributions and a
  checklist of the project requirements.
- The text is in the `.md` file. To build the PDF again after a change:
  `python -m pip install markdown beautifulsoup4 pypdf`, then `python docs/build_report.py` (needs Chrome or Edge).

## Usage

Run all commands from the project root, with the virtual environment active.

**1. First time only: create the saved models** (they are not in the repository / ZIP)

```
python -m src.regression.final_fit          # regression models from the saved best settings (~20 s)
python -m src.classification.final_model    # classification model from the saved best settings (~30 s)
```

The clustering models are created by `python main.py cluster` (see below).

**2. Use the application**

```
python main.py gui                                       # GUI (Streamlit) for everything
python main.py predict --task regression                 # ADR of the sample booking
python main.py predict --task classification             # cancellation of the sample booking
python main.py predict --task classification --json docs/sample_booking.json
python main.py cluster --inspect                         # saved clustering results, no training
```

GUI pages: predict one booking in real time (price, cancellation, customer group), dataset & EDA,
regression, classification and clustering results, and train / load the saved models.

**Input checks:** the GUI and the CLI refuse impossible bookings (children with no adult, no guests, 0 nights,
30 February, a price of 0, values the models never saw, …) and list every problem instead of predicting
(`src/inference/validate.py`).

**3. Reproduce every result**

```
python main.py analyze                       # data quality tables + EDA figures
python main.py train --task regression       # baseline, tuning, final fit, test, PCA (~5 min)
python main.py train --task classification   # baseline, tuning, PCA/LDA, final model + test (~20 min)
python main.py train --task clustering       # all 3 algorithms (~1 h, ~25 GB RAM: we used Google Colab High-RAM)
python -m pytest                             # 43 automatic checks (data, leakage lists, preprocessing, inference, input validation)
```

Single steps (each one reads the output of the previous one):

| Step | Command | Output |
|---|---|---|
| Load and check the data | `python -m src.data.load_data` | prints the shape |
| Data quality | `python -m src.data.quality` | 7 tables in `outputs/tables/` |
| EDA figures | `python -m src.data.eda_plots` | `outputs/figures/<column>_*.png` |
| Cleaning | `python -m src.preprocessing.clean` | prints rows before / after |
| Train/test split | `python -m src.data.split` | prints the split |
| Feature lists check | `python -m src.features.selection` | no target or leakage column in any list |
| Preprocessing check | `python -m src.preprocessing.pipeline` | no missing values after preprocessing |
| Regression baseline | `python -m src.regression.baseline` | `outputs/regression_baseline.csv` |
| Regression tuning | `python -m src.regression.tune` | `outputs/regression_tuning.csv`, `regression_best_params.json` |
| Regression final fit | `python -m src.regression.final_fit` | `artifacts/regression_*.joblib`, `regression_selected.json` |
| Regression test (once) | `python -m src.regression.evaluate` | `outputs/regression_final_test.csv`, 3 figures |
| Regression PCA | `python -m src.regression.pca_experiment` | `outputs/regression_pca.csv`, 1 figure |
| Classification baseline + tuning | `python -m src.classification.tune` | `outputs/tables/classification_baseline_cv.csv`, `classification_tuned_cv.csv` |
| Classification PCA / LDA | `python -m src.classification.pca_lda` | `outputs/tables/classification_pca_lda_cv.csv`, 1 figure |
| Classification final model + test (once) | `python -m src.classification.final_model` | `artifacts/classification_model.joblib`, test table and figure |
| Classification, all models on the test set (after the selection) | `python -m src.classification.evaluate` | `outputs/tables/classification_test_all_models.csv` |
| Clustering | `python main.py cluster` | `outputs/tables/clustering_*.csv`, 7 figures, `artifacts/clustering/` |

Random seed 42 everywhere, so the same commands give the same results.

## Project structure

```
├── README.md
├── requirements.txt
├── config.yaml
├── main.py              CLI (analyze, train, cluster, predict, gui)
├── app.py               GUI (Streamlit)
├── data/                H2.csv
├── docs/                report (md + pdf) and its builder, notes, sample booking
├── src/
│   ├── data/            loading, quality checks, EDA, split
│   ├── preprocessing/   cleaning and the shared preprocessing pipeline
│   ├── features/        feature lists (leakage audit) and HasCompany
│   ├── regression/      ADR: baseline, tuning, final fit, test, PCA
│   ├── classification/  IsCanceled: one file per model, metrics, tuning, PCA/LDA, final model, test
│   ├── clustering/      K-Means, Agglomerative, DBSCAN, metrics, plots
│   └── inference/       check the input, load saved pipelines, predict one booking
├── artifacts/           saved models and pipelines (created locally, not uploaded)
├── outputs/             result tables and figures
└── tests/               pytest checks (data, leakage lists, preprocessing, inference, input validation)
```

## Submission

- The ZIP contains everything except `artifacts/` and `venv/` (trained models are regenerated with the commands above).
- The saved models must exist on the laptop for the live discussion (step 1 of Usage).
