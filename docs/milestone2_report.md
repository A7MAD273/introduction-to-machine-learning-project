# CSE382 Final Project Report

**GitHub repository:** https://github.com/A7MAD273/introduction-to-machine-learning-project

<img src="images/asu_logo.png" alt="Faculty of Engineering, Ain Shams University" width="220">

CSE382 Introduction to Machine Learning

Final Project Report: City Hotel Booking Demand (H2)

Regression, Classification and Clustering

| Name | Student ID | GitHub username | Task |
|---|---|---|---|
| Ahmed Khaled Mohamed Abdullfatah Elraiany | 23p0364 | A7MAD273 | Classification, Clustering |
| Tervina Samir Bishay Fahem | 23p0363 | Tervinasamir65 | Clustering |
| Omar Kashef Ibrahim Said Labeb | 23P0298 | omarkashef2005-prog | Classification (with Mohamed Ashraf) |
| Mohamed Ashraf Salem Handok | 23p0377 | m7md19006-eng | Classification (with Omar Kashef) |
| Mahmoud Adel Kamal Essa | 23p0421 | Mahmoud-Adel793 | Regression |
| Juliana Hany Saad El Deen Waheeb | 23p0267 | julianasaad77-cyber | Regression |

## Abstract

This report presents an end-to-end machine learning project on the City Hotel file (H2) of the Hotel Booking Demand datasets.
The 79,330 raw bookings were checked, cleaned to 53,042 bookings, audited for data leakage, and used in three tasks: regression of
the average price per night (ADR), classification of cancellations (`IsCanceled`), and clustering of the bookings into customer groups.
In every task three algorithms were compared before and after tuning under one protocol, with all preprocessing inside the model
pipeline and the test set opened only after the final model was chosen.

XGBoost was selected for regression (test MAE **9.26**, R² **0.851**), Random Forest for classification (test F1 **0.611**, ROC-AUC
**0.789**), and K-Means with k = 5 for clustering (Silhouette **0.164**, best in all three internal measures). PCA and LDA did not
improve the supervised models, so these use the original features. The saved models are used by a command-line tool and a graphical
application, which check every booking and refuse impossible input before a model sees it.

### Objectives

- Understand and clean the H2 data, and explain every decision about the 31 source columns.
- Find and remove every column that would leak information from the future.
- Compare three regression, three classification and three clustering algorithms, untuned and tuned, with a fair protocol.
- Measure the effect of PCA and LDA on the models.
- Select one final model per task with a rule that is fixed before the test set is opened.
- Deliver a CLI and a GUI that load the saved models, validate the input and predict new bookings.

<!-- contents -->

## Project overview

One booking dataset, three tasks, one application. Every number in this report comes from the tables in `outputs/`.

<!-- diagram:The project from the raw file to the application -->

1. **H2.csv.** 79,330 bookings, 31 columns
2. **Clean.** 53,042 bookings left
3. **Leakage audit.** 20 / 21 / 10 features
4. **Split.** 80% train, 20% test
5. **Train and tune.** cross-validation on train
6. **Test.** after the choice
7. **Application.** CLI and GUI, saved models

| Task | Target | Models compared | Selected model | Selection rule | Main result |
|---|---|---|---|---|---|
| Regression | ADR | Ridge, Random Forest, XGBoost | XGBoost (tuned) | lowest tuned CV MAE | test MAE 9.26, R² 0.851 |
| Classification | IsCanceled | Logistic Regression, Random Forest, XGBoost | Random Forest (tuned) | highest tuned CV F1 | test F1 0.611, ROC-AUC 0.789 |
| Clustering | none | K-Means, Agglomerative, DBSCAN | K-Means, k = 5 | best in at least 2 of 3 measures | Silhouette 0.164, 5 groups |

*Table: The three tasks and their selected models*

> **Column names.** The report and the code use the exact source labels of the dataset (specification, Section 4),
> for example `LeadTime` and `ADR`. No column was renamed. The only new column is `HasCompany` (Section 1.7).

## 1. Data understanding and preprocessing

### 1.1 Dataset

| Value | Meaning |
|---|---|
| 79,330 | bookings in H2.csv |
| 31 | source columns |
| 53,042 | bookings after cleaning |
| 30.2% | canceled, after cleaning |

*Table: Size of the dataset*

- **Source:** Hotel Booking Demand datasets, City Hotel file **H2.csv** only (António, Almeida & Nunes, 2019).
  H1 is not used. Arrivals from 1 July 2015 to 31 August 2017.
- **Loading** (`src/data/load_data.py`): removes the padding spaces in text values (`"HB       "` → `"HB"`), turns the
  text `"NULL"` into a real missing value, and stops with an error if the shape is not (79,330, 31).

### 1.2 Data quality

Code: `python -m src.data.quality` → 7 tables in `outputs/tables/`. Notes: `docs/data_quality_notes.md`.

- **Types.** 16 integer, 2 decimal (`ADR`, and `Children` only because of its 4 missing values) and 13 text columns. `Agent` and `Company` look like numbers but are **IDs**, so they are treated as categories. `ReservationStatusDate` is a date stored as text.
- **Duplicates.** **25,902 rows (32.65%)** are exact copies of another row. A copy in train and another in test would make the test score look better than it is. 65.8% of the copies were canceled, so they also distort the cancel rate.
- **Unusual values.** 167 bookings with no guests, 331 with zero nights, 1,208 with ADR = 0, 390 with no adults, 2,704 booked more than a year ahead, 7 longer than 30 nights, and one ADR of 5,400 (the next highest is 510).
- **Cardinality.** `Agent` has 223 values, `Company` 207, `Country` 166, `ReservationStatusDate` 864. All other text columns have 12 or fewer, so one-hot encoding is fine for them.

| Column | Missing | % | Meaning | Handling |
|---|---|---|---|---|
| Company | 75,641 | 95.35 | booking not made through a company | replaced by the flag `HasCompany` (0/1) |
| Agent | 8,131 | 10.25 | booking made directly, no travel agent | filled with the category "None" (a real group) |
| Country | 24 | 0.03 | unknown | column removed (leakage, Section 2) |
| Children | 4 | 0.01 | not recorded | filled with the median (0), learned on train only |

*Table: Missing values and their handling (`missing_values.csv`)*

| Column | Min | Median | Mean | Max |
|---|---|---|---|---|
| LeadTime (days) | 0 | 74 | 109.7 | 629 |
| ADR | 0 | 99.9 | 105.3 | 5,400 |
| StaysInWeekNights | 0 | 2 | 2.2 | 41 |
| StaysInWeekendNights | 0 | 1 | 0.8 | 16 |
| Adults | 0 | 2 | 1.9 | 4 |
| DaysInWaitingList | 0 | 0 | 3.2 | 391 |

*Table: Ranges of the raw data (`summary_statistics.csv`)*

### 1.3 Exploratory analysis: skewed variables and outliers

Code: `python -m src.data.eda_plots` draws every column (histogram, boxplot, violin and Q-Q plot for numbers; bar and
pie chart for categories; correlation bars) → `outputs/figures/<column>_*.png`.

<!-- figs:2 -->

![ADR before cleaning: the single value 5,400 stretches the whole axis](../outputs/figures/ADR_numeric.png)

![LeadTime: right-skewed, many bookings close to arrival](../outputs/figures/LeadTime_numeric.png)

| Column | Skewness | IQR outliers | Comment |
|---|---|---|---|
| Babies | 44.8 | 0.5% | almost always 0 |
| ADR | 23.2 | 4.3% | one extreme value (5,400) creates most of the skew |
| PreviousBookingsNotCanceled | 23.1 | 2.0% | almost always 0 |
| PreviousCancellations | 16.6 | 6.8% | almost always 0 |
| DaysInWaitingList | 10.3 | 4.3% | 96% are 0 |
| StaysInWeekNights | 3.0 | 0.9% | long right tail (up to 41) |
| LeadTime | 1.4 | 3.2% | right tail, up to 629 days |
| Adults | −0.4 | 26.6% | almost always 2, so every 1 or 3 counts as an "outlier" |

*Table: Skewness and IQR outliers (`skew_and_outliers.csv`)*

**What we did with them**

- **The IQR rule deletes nothing.** For ADR it would remove 2,490 bookings (4.7%), mostly real summer prices, and it would use the test rows to decide. Only the impossible ADR = 5,400 is removed (rule ADR ≤ 1000).
- **Long stays and early bookings stay.** They are real bookings, and they even form their own clusters (Section 5).
- **Skewed inputs are not transformed.** Random Forest and XGBoost do not need it. After cleaning, ADR is only mildly skewed (0.78), so MAE stays in price units.
- **Near-zero columns** (Babies, PreviousCancellations, …) stay in the supervised tasks but leave clustering, where they would dominate the distances (Section 5.3).

### 1.4 Cleaning

Code: `src/preprocessing/clean.py`. Fixed rules only (nothing is learned from the data), applied **before** the split.

| Step | Rows removed | Rows left |
|---|---|---|
| Raw file | – | 79,330 |
| Remove exact duplicates | 25,902 | 53,428 |
| Remove bookings with no guests or zero nights, and ADR > 1000 | 386 | **53,042** |

*Table: Rows removed by each cleaning step*

- **Kept on purpose:** ADR = 0 (722 rows; 459 are "Complementary" free stays), bookings with children but no adults
  (219 rows, recorded that way by the hotel), and stays longer than 30 nights.
- **Cancel rate:** 41.7% before cleaning, **30.2%** after.

### 1.5 Train / test split and validation strategy

Code: `src/data/split.py`.

- **Train: 80%.** 42,433 bookings. Baselines, tuning and model selection use only these rows.
- **Validation: cross-validation.** Done inside the train set (train/test + CV, which the specification allows). Regression 3-fold, classification 5-fold stratified.
- **Test: 20%.** 10,609 bookings, opened only after the final model of each task was chosen.

<!-- end -->

- `random_state = 42`, stratified on `IsCanceled`: 30.2% canceled in both sets.
- Regression and classification share the same split, so no test booking is ever seen in training by any task.
- Clustering has no target and no test set: it uses all 53,042 bookings.
- One seed (42) is used everywhere (`config.yaml`).

### 1.6 Preprocessing pipeline

Code: `src/preprocessing/pipeline.py`, `build_preprocessor()`.

| Column type | Step 1 | Step 2 |
|---|---|---|
| Numbers | fill missing with the **median** | `StandardScaler` (mean 0, std 1) |
| Categories | fill missing with **"None"** | `OneHotEncoder`; categories in < 1% of the training rows are grouped into one "infrequent" column |

*Table: Preprocessing steps by column type*

- **Why scale:** Ridge, Logistic Regression, PCA, LDA and distance-based clustering need it. It does not change the tree models.
- **Why group rare categories:** it keeps the number of columns small (`Agent`: 215 IDs → 8 kept + 1 group).
- **Output columns:** regression 58, classification 58, clustering 35.

> **Decision.** The preprocessor is **unfitted** and sits **inside** each model's scikit-learn `Pipeline`. In every CV
> fold it is fitted on the training part only, and the saved model file already contains the fitted preprocessing.

### 1.7 Feature selection and engineering

Code: `src/features/selection.py`. Check: `python -m src.features.selection` (no target and no leakage column in any list).

**Engineered feature:** `HasCompany` = 1 if `Company` is not missing, else 0. `Company` is 95% empty and has 207 IDs;
the flag keeps its information in one column (company bookings cancel 12% of the time, the others 31%).

**Totals:** regression **20** features, classification **21** (the 20 + `ADR`), clustering **10**. Columns with a weak effect
alone (e.g. `ArrivalDateDayOfMonth`) stay in the supervised tasks: they are known at the prediction point, and the tree
models can combine them with other columns.

**Decision for all 31 columns.** ✔ used, ✖ not used. The numbers come from the cleaned data: average ADR for
regression, cancel rate for classification. Section 2 explains every ✖.

<!-- table:matrix -->

| # | Column | Regression | Classification | Clustering |
|---|---|---|---|---|
| 1 | IsCanceled | ✖ future outcome | 🎯 target | ✖ outcome (describe only) |
| 2 | LeadTime | ✔ | ✔ ≤7 days 11% → >180 days 45% canceled | ✔ |
| 3 | ArrivalDateYear | ✖ never repeats | ✖ never repeats | ✖ split clusters by year |
| 4 | ArrivalDateMonth | ✔ season: Jan 86 → May 128 | ✔ Sep 25% → Apr 34% | ✖ split clusters by date (describe only) |
| 5 | ArrivalDateWeekNumber | ✔ finer season | ✔ | ✖ copy of month (r = 0.995) |
| 6 | ArrivalDateDayOfMonth | ✔ | ✔ | ✖ date (describe only) |
| 7 | StaysInWeekendNights | ✔ | ✔ 0 nights 28% → 3+ 59% | ✔ |
| 8 | StaysInWeekNights | ✔ | ✔ 0 nights 24% → 6+ 57% | ✔ |
| 9 | Adults | ✔ 1 adult 94 → 3 adults 156 | ✔ | ✔ |
| 10 | Children | ✔ with children 153 vs 107 | ✔ | ✖ almost always 0 (describe only) |
| 11 | Babies | ✔ | ✔ | ✖ near-zero variance |
| 12 | Meal | ✔ HB 138, BB 112 | ✔ | ✔ |
| 13 | Country | ✖ may be set at arrival | ✖ may be set at arrival | ✖ set at arrival |
| 14 | MarketSegment | ✔ Online TA 120, Corporate 84 | ✔ Online TA 36%, Corporate 12% | ✔ |
| 15 | DistributionChannel | ✖ copy of MarketSegment | ✖ copy of MarketSegment | ✖ copy of MarketSegment |
| 16 | IsRepeatedGuest | ✔ | ✔ 12% vs 31% | ✖ near-zero variance |
| 17 | PreviousCancellations | ✔ | ✔ 69% vs 29% | ✖ near-zero variance |
| 18 | PreviousBookingsNotCanceled | ✔ | ✔ | ✖ near-zero variance |
| 19 | ReservedRoomType | ✔ room A 100 → G 204 | ✔ | ✔ |
| 20 | AssignedRoomType | ✖ decided at arrival | ✖ decided at arrival | ✖ set at arrival |
| 21 | BookingChanges | ✖ grows after booking | ✖ grows after booking | ✖ grows after booking |
| 22 | DepositType | ✔ | ✔ Non Refund 97% (checked, Section 2.3) | ✖ near-zero variance |
| 23 | Agent | ✔ grouped | ✔ grouped | ✔ grouped |
| 24 | Company | ✔ as HasCompany | ✔ as HasCompany | ✖ HasCompany almost always 0 (describe only) |
| 25 | DaysInWaitingList | ✔ ends at confirmation | ✔ ends at confirmation | ✖ near-zero variance |
| 26 | CustomerType | ✔ | ✔ Transient 33%, Group 9% | ✔ |
| 27 | ADR | 🎯 target | ✔ price agreed at booking | ✔ |
| 28 | RequiredCarParkingSpaces | ✖ requested at arrival | ✖ requested at arrival (0% canceled) | ✖ set at arrival |
| 29 | TotalOfSpecialRequests | ✖ grows after booking | ✖ grows after booking | ✖ grows after booking (describe only) |
| 30 | ReservationStatus | ✖ final outcome | ✖ equals the label | ✖ outcome |
| 31 | ReservationStatusDate | ✖ set when the booking ends | ✖ set when the booking ends | ✖ outcome |

*Table: Decision for all 31 columns in the three tasks*

## 2. Leakage audit

Leakage means that the model uses information it would **not have** at the moment it is used, so the scores look better
than they will be in real use. We checked three kinds:

- **Direct.** A column that is, or contains, the answer.
- **Timing.** A column that is filled or changed after the prediction point.
- **Process.** Information from the validation or test rows that reaches training through cleaning, preprocessing, tuning or evaluation.

### 2.1 Prediction and analysis points

<!-- chart:timeline:What is known at each moment of a booking -->

| Task | Point in the booking lifecycle | Why |
|---|---|---|
| Regression (ADR) | the moment the booking is **confirmed** | the hotel wants to estimate the price of a new booking |
| Classification (IsCanceled) | the moment the booking is **confirmed** | the hotel can then ask for a deposit, plan overbooking or contact the guest |
| Clustering | **booking time** | segments should describe bookings as they arrive, not their outcome |

*Table: Prediction and analysis points*

> **Rule for every column.** Keep it only if it is surely known at that point, does not reveal the answer, and is not a
> copy of another column.

### 2.2 Direct and timing leakage: removed columns

| Column | Problem | Evidence (cleaned data) | Reg | Clf | Clu |
|---|---|---|---|---|---|
| ReservationStatus | **is** the outcome | Check-Out = 0% canceled, Canceled / No-Show = 100% canceled | ✖ | ✖ | ✖ |
| ReservationStatusDate | set when the booking ends (cancellation or check-out date) | Check-Out: median 3 days after arrival; Canceled: median 36 days before arrival | ✖ | ✖ | ✖ |
| IsCanceled | outcome in the future | – | ✖ | target | ✖ |
| AssignedRoomType | decided at check-in; a canceled booking never gets a room | assigned ≠ reserved → only 5% canceled (vs 30%) | ✖ | ✖ | ✖ |
| RequiredCarParkingSpaces | usually asked at arrival | bookings with a parking space: **0%** canceled | ✖ | ✖ | ✖ |
| BookingChanges | keeps growing after the booking is made | 17% canceled with changes vs 33% without | ✖ | ✖ | ✖ |
| TotalOfSpecialRequests | keeps growing after the booking is made | 22% vs 39% canceled | ✖ | ✖ | ✖ |
| Country | may be filled or corrected at check-in | Portugal 38% canceled vs 28% for the others | ✖ | ✖ | ✖ |

*Table: Columns removed because of direct or timing leakage*

> **Why they are dangerous.** They would make the classifier look very good ("parking requested → not canceled"), but
> only because the guest had already arrived.

### 2.3 Indirect risks we checked

| Risk | What we found | Decision |
|---|---|---|
| **DepositType "Non Refund"** is 97.2% canceled (844 bookings) | the deposit type is chosen **when the booking is made**. These bookings are 60% Groups and 32% Offline TA/TO, median lead time 198 days (vs 50 for No Deposit): agencies blocking rooms and releasing them | kept: known at the prediction point; a real pattern of this hotel, not future information |
| **DaysInWaitingList** | counts days **before** confirmation | kept; it ends at our prediction point (the most debatable feature, so stated explicitly) |
| **ADR as input of the classifier** | the price is agreed when the booking is made | kept for classification; it is the target of regression only |
| **ArrivalDateYear** | not leakage, but 2015–2017 never repeat; with a random split it looks useful only because the same years are in train and test | removed (it cannot generalize to future years); month and week number repeat every year, so they are kept |
| **Duplicate rows** | the same booking could be in train and test | removed **before** the split (Section 1.4) |
| **IsCanceled used to stratify the split** | it only decides which row goes to train or test; it is never an input of the regression model | allowed; it gives the same 30.2% cancel rate in both sets |
| **ADR = 0 filter (regression)** | a fixed rule (`ADR > 0`), nothing learned from the data | applied to train and test separately |
| **Columns derived from the target** | e.g. total revenue = ADR × nights | none created |

*Table: Indirect leakage risks and decisions*

### 2.4 Leakage risks per task

- **Regression (ADR).** Main risk: columns filled after confirmation (assigned room, changes, special requests, parking) or the outcome (`IsCanceled`, `ReservationStatus`), because a canceled booking may get a different price record. All are removed. No column computed from ADR is used.
- **Classification (IsCanceled).** The strongest risk: `ReservationStatus` equals the label, and assigned room, parking, changes, special requests and `Country` are filled or changed mostly for guests who arrive. All are removed. `DepositType` was checked and kept.
- **Clustering.** The risk is that the groups become "canceled vs not canceled". Outcome and after-booking columns only **describe** the groups afterwards (Dolnicar et al., 2018). Settings are chosen with internal measures, never with labels.

### 2.5 Why each selected feature is appropriate

| Feature(s) | Known at the prediction point because |
|---|---|
| LeadTime | days between booking and arrival; fixed when the booking is made |
| ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth | the requested arrival date |
| StaysInWeekendNights, StaysInWeekNights | the requested stay |
| Adults, Children, Babies | given by the guest when booking |
| Meal, ReservedRoomType, DepositType, CustomerType | chosen when booking |
| MarketSegment, Agent, HasCompany | how and through whom the booking was made |
| IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled | history of **earlier** bookings of the guest |
| DaysInWaitingList | ends at confirmation |
| ADR (classification and clustering inputs only) | price agreed at booking |

*Table: Why each selected feature is known at the prediction point*

### 2.6 How the stages are separated

| Stage | Data it learns from | How |
|---|---|---|
| Cleaning (duplicates, impossible rows) | nothing learned | fixed rules, before the split |
| Feature selection | nothing learned from the test set | decided from the meaning and timing of each column |
| Feature engineering (`HasCompany`) | nothing learned | fixed rule (`Company` not missing) |
| Imputation, scaling, one-hot encoding | train folds only | inside the `Pipeline`, refitted in every CV fold |
| PCA / LDA | train folds only (LDA also uses the train labels) | a step inside the `Pipeline` |
| Baselines and tuning | train set only | cross-validation (`cross_validate`, `GridSearchCV`, `RandomizedSearchCV`) |
| Model selection | train set only | best tuned **CV** score |
| Final fit | whole train set | the selected settings |
| Final evaluation | **test set** | after the choice; never used to change a setting |
| Inference | saved pipeline | `joblib.load`, no refitting |

*Table: How the stages are separated*

## 3. Task A – Regression (ADR)

Code: `src/regression/`. Outputs: `outputs/regression_*.csv / .json`, figures `outputs/figures/regression_*.png`.

### 3.1 Goal and data

- **Goal:** predict the ADR (average price per night) at the moment the booking is confirmed (Section 2.1).
- **Scope:** paid bookings only (ADR > 0). Free stays have a price of zero by arrangement, not by market, so they do not
  answer the question "what will this booking cost per night?".
- **Features:** the 20 features of Section 1.7 → **58 columns** after preprocessing.
- **Target in the train set:** mean 111.8, median 106, skew 0.78, maximum 510. It is not transformed, so errors stay in price units.

| Stage | Rows |
|---|---|
| After cleaning (Section 1.4) | 53,042 |
| Train / test (shared split, Section 1.5) | 42,433 / 10,609 |
| After removing ADR = 0 (this task only) | **41,861 / 10,459** |

*Table: Rows used in the regression task*

The train set had 572 rows with ADR = 0 (no negative values); 356 of them are Complementary, a segment where 93.2% of
bookings are free. The rule is fixed, so it is applied to train and test without leakage.

### 3.2 Models and protocol

- **Ridge.** Linear regression with L2 regularization. A simple, fast reference.
- **Random Forest.** Ensemble, bagging of trees. Non-linear, handles interactions.
- **XGBoost.** Ensemble, gradient boosting. Usually the strongest on tabular data.

<!-- end -->

- **Same protocol for all:** the shared preprocessing inside a `Pipeline`, **3-fold KFold** (shuffle, seed 42) on the
  train set, the same folds for every model. 3 folds keep the random search fast (60 settings × 3 fits).
- **Metrics:** MAE, RMSE, R² and the fit time. **MAE is the main one:** it is in price units and is less affected by a few
  very expensive bookings than RMSE.
- **Baseline:** library defaults, only `random_state = 42` fixed (`baseline.py`).
- **Tuning:** `RandomizedSearchCV`, 20 random settings per model, **optimized for MAE** (`tune.py`).

| Model | Search space | Best configuration |
|---|---|---|
| Ridge | alpha: log-uniform 0.01 – 100 | alpha = 0.012 |
| Random Forest | n_estimators 100–399, max_depth {None, 10, 20, 30}, min_samples_split 2–10, min_samples_leaf 1–5, max_features {1.0, 0.5, 0.3} | 154 trees, max_depth 30, min_samples_split 4, min_samples_leaf 1, max_features 1.0 |
| XGBoost | n_estimators 200–699, max_depth 3–10, learning_rate log-uniform 0.02–0.3, subsample 0.6–1.0, colsample_bytree 0.5–1.0, min_child_weight 1–10 | 648 trees, max_depth 8, learning_rate 0.099, subsample 0.75, colsample_bytree 0.83, min_child_weight 3 |

*Table: Regression: search spaces and best configurations (`regression_best_params.json`)*

### 3.3 Baseline vs tuned (3-fold CV on the train set)

<!-- chart:reg_mae:CV MAE of the regression models before and after tuning (shorter is better) -->

| Model | Stage | CV MAE ↓ | CV RMSE ↓ | CV R² ↑ | Fit time (s) |
|---|---|---|---|---|---|
| Ridge | baseline | 15.955 | 22.474 | 0.679 | 0.14 |
| Ridge | tuned | 15.873 | 22.395 | 0.681 | 0.14 |
| Random Forest | baseline | 10.787 | 17.887 | 0.797 | 1.18 |
| Random Forest | tuned | 10.831 | 17.797 | 0.799 | 1.53 |
| XGBoost | baseline | 11.220 | 17.182 | 0.812 | 0.54 |
| **XGBoost** | **tuned** | **9.815** | **16.171** | **0.834** | 1.61 |

*Table: Regression: baseline and tuned models, 3-fold CV*

(`outputs/regression_baseline.csv`, `outputs/regression_tuning.csv`. Search time: Ridge 10.6 s, Random Forest 93.5 s, XGBoost 64.4 s.)

- **Ridge** is the weakest: ADR does not depend linearly on the inputs (season × room type × number of guests), and its
  only parameter changes almost nothing.
- **Random Forest** did not improve (MAE 10.787 → 10.831, a very small change); RMSE and R² improved slightly. Its defaults
  were already good and 20 random settings did not find a clearly better one. We report this as it is.
- **XGBoost** gained the most (11.22 → 9.82), because its default depth and learning rate are not ideal here. An error of
  about 9.8 per night compares with a mean ADR of about 112.

### 3.4 PCA experiment

Code: `src/regression/pca_experiment.py`. PCA is fitted on the preprocessed train data, inside the `Pipeline`.

![Regression: cumulative explained variance of PCA](../outputs/figures/regression_pca_variance.png)

- **Explained variance:** PC1 15.0%, PC2 8.6%, PC3 7.6%.
- **17 components** reach 90%, **24** reach 95%, 36 reach 99%.
- **Kept: 24 components (95%)**, a common threshold. It removes 34 of the 58 columns and keeps most of the variance.
- LDA needs classes, so it is not applied to regression.

| Model | Features | CV MAE | CV RMSE | CV R² | Fit time (s) |
|---|---|---|---|---|---|
| Ridge | original (58 columns) | **15.955** | **22.474** | **0.679** | 1.7 |
| Ridge | PCA 95% (24 components) | 21.398 | 28.893 | 0.470 | 1.7 |
| Random Forest | original (58 columns) | **10.787** | **17.887** | **0.797** | 5.6 |
| Random Forest | PCA 95% (24 components) | 13.174 | 20.704 | 0.728 | 49.1 |
| XGBoost | original (58 columns) | **11.220** | **17.182** | **0.812** | 0.6 |
| XGBoost | PCA 95% (24 components) | 14.262 | 21.085 | 0.718 | 0.9 |

*Table: Regression with and without PCA, 3-fold CV, default settings*

> **Decision.** PCA made **all three models worse**, so the deployed model uses the original features.

- Most columns are one-hot indicators of different categories, so there is little redundancy to compress.
- PCA keeps variance, not the information about ADR: a rare room type has low variance but matters for the price.
- Trees split on single meaningful columns ("room type = G"); PCA mixes the columns, so these splits are lost. Random
  Forest also became 9× slower, because every component is continuous.

### 3.5 Model selection and final test

> **Selected: XGBoost (tuned).** Rule: the tuned model with the **lowest CV MAE** on the train set (ties: RMSE, then R²).
> The choice is saved in `outputs/regression_selected.json` and the inference code reads it from there; nothing is hard-coded.

`src/regression/evaluate.py` then opens the test set (10,459 paid bookings, `outputs/regression_final_test.csv`):

| Model | Baseline MAE | Tuned MAE | Baseline RMSE | Tuned RMSE | Baseline R² | Tuned R² |
|---|---|---|---|---|---|---|
| Ridge | 15.991 | 15.934 | 22.272 | 22.241 | 0.672 | 0.673 |
| Random Forest | 9.843 | 9.919 | 16.527 | 16.476 | 0.820 | 0.821 |
| **XGBoost (selected)** | 10.863 | **9.263** | 16.354 | **15.036** | 0.823 | **0.851** |

*Table: Regression: all models on the test set (`regression_final_test.csv`)*

- The selected model is the best on all three test metrics, which confirms the CV choice. MAE 9.26 is about 8% of the average ADR.
- The test error is not worse than CV (9.26 vs 9.82), so there is **no sign of overfitting**. It is slightly lower because
  each CV model trained on only 2/3 of the train set.
- All models are shown for comparison; the test results were **not** used to choose or re-tune anything.

<!-- figs:2 -->

![Predicted vs actual ADR on the test set](../outputs/figures/regression_pred_vs_actual.png)

![Residuals on the test set](../outputs/figures/regression_residuals.png)

![The 15 most important features of the selected XGBoost](../outputs/figures/regression_feature_importance.png)

- The points follow the diagonal and the residuals are centred on 0.
- **Largest errors:** very cheap bookings (ADR below about 25) are over-predicted and very expensive ones (above about 250)
  under-predicted, because such prices are rare in training.
- **Most important inputs:** the reserved room type, then the meal plan, a few agents and the winter months. Price depends
  mainly on the room and the season.

### 3.6 Limitations

- 20 random settings per model may miss better configurations, especially for Random Forest.
- `DaysInWaitingList` depends on how the prediction point is understood (Section 2.3).
- 3-fold CV (instead of 5) keeps the random search fast; all regression models use the same folds, so the comparison is fair.
- Very cheap and very expensive bookings have the largest errors.

## 4. Task B – Classification (IsCanceled)

Code: `src/classification/`. Outputs: `outputs/tables/classification_*.csv`, figures `outputs/figures/classification_*.png`.

### 4.1 Goal and data

- **Goal:** predict, at the moment the booking is **confirmed**, whether it will be canceled. The hotel can then plan
  overbooking, ask for a deposit, or contact guests who are likely to cancel.
- **Features:** the 20 regression features + `ADR` (the price is agreed when the booking is made) → **58 columns** after
  preprocessing. Removed columns and the `DepositType` check: Section 2.
- **Preprocessing:** the shared pipeline of Section 1.6, **inside** a scikit-learn `Pipeline` with the model.

| Set | Bookings | Canceled |
|---|---|---|
| Train (80%) | 42,433 | 30.2% |
| Test (20%) | 10,609 | 30.2% |

*Table: Rows used in the classification task*

### 4.2 Models and protocol

- **Logistic Regression.** Linear classifier. The simple reference.
- **Random Forest.** Ensemble, bagging of trees.
- **XGBoost.** Ensemble, gradient boosting.

<!-- end -->

- **Same protocol for all:** 5-fold **stratified** cross-validation on the train set (the same 5 folds, seed 42).
- **Measures:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and the time.

**Why F1 and not accuracy.** Only 30% of bookings are canceled. A model that always says "not canceled" gets 70% accuracy
and finds no cancellation at all. So the main measure is F1.

- **Precision.** Of the bookings we flag as "canceled", how many really are.
- **Recall.** Of the bookings that really are canceled, how many we find.
- **F1.** The balance of both: 2 × precision × recall / (precision + recall).

### 4.3 Tuning

`GridSearchCV`, the same 5 folds, best configuration chosen by **F1**. `class_weight` / `scale_pos_weight` give more
weight to the canceled class; 2.3 = not canceled / canceled (70 / 30).

| Model | Search space | Settings tried | Best configuration |
|---|---|---|---|
| Logistic Regression | `C`: 0.01, 0.1, 1, 10 · `class_weight`: None, balanced | 8 | C = 0.1, balanced |
| Random Forest | `n_estimators`: 300 · `max_depth`: None, 20 · `min_samples_leaf`: 1, 3, 5 · `max_features`: sqrt, 0.5 · `class_weight`: None, balanced | 24 | 300 trees, max_depth 20, max_features sqrt, min_samples_leaf 1, balanced |
| XGBoost | `n_estimators`: 300, 600 · `max_depth`: 4, 6, 8 · `learning_rate`: 0.05, 0.1 · `subsample`: 0.8, 1.0 · `scale_pos_weight`: 1, 2.3 | 48 | 600 trees, max_depth 6, learning_rate 0.05, subsample 1.0, scale_pos_weight 2.3 |

*Table: Classification: search spaces and best configurations*

### 4.4 Baseline vs tuned (5-fold CV on the train set)

<!-- chart:clf_f1:CV F1 of the classification models before and after tuning (longer is better) -->

| Model | Stage | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Time (s) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | baseline | 0.733 | 0.664 | 0.234 | 0.346 | 0.743 | 0.571 | 3.5 |
| Logistic Regression | tuned | 0.656 | 0.458 | 0.768 | 0.574 | 0.745 | 0.574 | 24 |
| Random Forest | baseline | 0.742 | 0.597 | 0.444 | 0.509 | 0.770 | 0.607 | 7.7 |
| **Random Forest** | **tuned** | 0.702 | 0.505 | **0.773** | **0.611** | **0.788** | **0.635** | 784 |
| XGBoost | baseline | 0.746 | 0.633 | 0.382 | 0.477 | 0.780 | 0.627 | 5.5 |
| XGBoost | tuned | 0.705 | 0.507 | 0.755 | 0.607 | 0.785 | 0.633 | 191 |

*Table: Classification: baseline and tuned models, 5-fold CV*

(`classification_baseline_cv.csv`, `classification_tuned_cv.csv`. Time: the 5-fold CV for the baselines, the whole grid search for the tuned models.)

- The baselines look good on accuracy but **miss most cancellations** (recall 0.23–0.44).
- Tuning raised **F1 for all three models** (+0.10 to +0.23) and recall to about 0.77.
- Accuracy went **down** (−0.04 to −0.08), as expected: the balanced weights make the models flag more bookings, so they
  find many more real cancellations and also make more false alarms.
- ROC-AUC barely changes: tuning moved the balance between precision and recall more than it improved the ranking.

### 4.5 PCA and LDA

Code: `src/classification/pca_lda.py`. Both are steps **inside** the `Pipeline`, fitted on the training folds only. This
is important for LDA, because it uses the labels.

![Classification: cumulative explained variance of PCA](../outputs/figures/classification_pca_variance.png)

- **PCA:** **25 components** keep **95%** of the variance of the 58 columns. The first holds only 15% and the first three
  32%: the information is spread over many directions.
- **LDA:** uses the labels to find the direction that separates the classes best. With 2 classes it gives at most
  **1** component (number of classes − 1).

<!-- chart:clf_repr:CV F1 of the tuned classifiers with the original, PCA and LDA features -->

| Model | Features | Columns | Accuracy | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | original | 58 | 0.656 | 0.768 | **0.574** | **0.745** | **0.574** |
| Logistic Regression | PCA | 25 | 0.650 | 0.742 | 0.561 | 0.723 | 0.530 |
| Logistic Regression | LDA | 1 | 0.656 | 0.741 | 0.566 | 0.734 | 0.558 |
| Random Forest | original | 58 | 0.702 | 0.773 | **0.611** | **0.788** | **0.635** |
| Random Forest | PCA | 25 | 0.709 | 0.662 | 0.579 | 0.764 | 0.595 |
| Random Forest | LDA | 1 | 0.665 | 0.637 | 0.534 | 0.705 | 0.525 |
| XGBoost | original | 58 | 0.705 | 0.755 | **0.607** | **0.785** | **0.633** |
| XGBoost | PCA | 25 | 0.708 | 0.689 | 0.588 | 0.765 | 0.604 |
| XGBoost | LDA | 1 | 0.671 | 0.698 | 0.562 | 0.729 | 0.555 |

*Table: Tuned classifiers with the original, PCA and LDA features, 5-fold CV*

(`classification_pca_lda_cv.csv`, the three tuned models, 5-fold CV)

> **Decision.** The **original features are best for every model** (highest F1, ROC-AUC and PR-AUC), so the deployed model uses them.

- PCA throws away 5% of the variance and mixes the columns, which hurts the tree models most.
- LDA squeezes everything into 1 number, which is too little information for the tree models.

### 4.6 Model selection and final test

> **Selected: Random Forest (tuned).** Rule: the tuned model with the **highest mean 5-fold CV F1** on the train set:
> Random Forest 0.611, XGBoost 0.607, Logistic Regression 0.574. It is also the best on ROC-AUC and PR-AUC. The test set
> played no part in this choice.

`src/classification/final_model.py` fits it on the whole train set and tests it on the 10,609 test bookings:

| Set | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| CV (train) | 0.702 | 0.505 | 0.773 | 0.611 | 0.788 | 0.635 |
| **Test** | **0.704** | **0.506** | **0.770** | **0.611** | **0.789** | **0.630** |

*Table: Selected Random Forest: CV and test results*

|  | Predicted: not canceled | Predicted: canceled |
|---|---|---|
| **Actually not canceled** (7,405) | 4,997 correct | 2,408 false alarms |
| **Actually canceled** (3,204) | 737 missed | 2,467 found |

*Table: Confusion matrix of the selected model on the test set*

- Test and CV results are almost the same: the model does **not overfit**, and the CV estimate was reliable.
- It finds **77% of the cancellations** (2,467 of 3,204). About half of the bookings it flags are real cancellations.
- For a hotel this trade-off is usually acceptable: a missed cancellation means an empty room, a false alarm only means
  an extra reminder or a deposit request.

![Confusion matrix, ROC and precision-recall curves of the selected model on the test set](../outputs/figures/classification_test_results.png)

| Model | Stage | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | baseline | 0.738 | 0.682 | 0.247 | 0.363 | 0.747 | 0.581 |
| Logistic Regression | tuned | 0.661 | 0.463 | 0.769 | 0.578 | 0.749 | 0.584 |
| Random Forest | baseline | 0.741 | 0.597 | 0.439 | 0.506 | 0.771 | 0.610 |
| **Random Forest (selected)** | **tuned** | 0.704 | 0.506 | **0.770** | **0.611** | **0.789** | 0.630 |
| XGBoost | baseline | 0.751 | 0.651 | 0.379 | 0.479 | 0.786 | **0.635** |
| XGBoost | tuned | 0.707 | 0.509 | 0.757 | 0.609 | 0.787 | 0.633 |

*Table: Classification: all models on the test set (`classification_test_all_models.csv`)*

This table was computed **after** the selection, only for the comparison; nothing was chosen or re-tuned with it. The test
order of the tuned models by F1 is the same as in CV.

### 4.7 Limitations

- The decision threshold is the default 0.5. Moving it would trade recall against precision; it was not tuned.
- Precision is about 0.5: half of the "canceled" warnings are false alarms.
- "Non Refund" deposits are almost always canceled; the model relies on this pattern, which may be specific to this hotel.
- Random Forest tuning is the slowest step (about 13 minutes).

## 5. Task C – Clustering

Code: `src/clustering/`. Outputs: `outputs/tables/clustering_*.csv`, figures `outputs/figures/clustering_*.png`, models
in `artifacts/clustering/`. The results come from one run of `python main.py cluster` on Google Colab (High-RAM, 51 GB, 14 Dec 2026).

### 5.1 Goal and data

- **Goal:** find groups of bookings (customer segments) without using any label. The hotel can use them for pricing and
  marketing, and a new booking can be put into a group.
- **Rows:** all 53,042 cleaned bookings. There is no target, so there is no train/test split.

- **Used to build the clusters (10).** LeadTime, StaysInWeekendNights, StaysInWeekNights, Adults, Meal, MarketSegment, ReservedRoomType, Agent, CustomerType, ADR
- **Used only afterwards, to describe them.** IsCanceled, TotalOfSpecialRequests, IsRepeatedGuest, DepositType, ArrivalDateMonth, Children, HasCompany

### 5.2 Preprocessing and PCA

<!-- diagram:Clustering: from the features to the three algorithms -->

1. **10 features.** chosen in Section 5.3
2. **Scale and encode.** 35 columns
3. **PCA.** 10 components, 91.1% of the variance
4. **3 algorithms.** untuned and tuned

![Clustering: explained variance of PCA (35 columns)](../outputs/figures/clustering_pca_variance.png)

- PCA finds new axes; the **eigenvalue** of an axis is how much variance it holds: PC1 22.4%, PC2 18.0%, PC3 13.1%.
- The eigenvalues are **not equal**, so the data can be compressed: 10 of 35 axes are enough for 91.1%.
- If they were all equal, every axis would hold 1/35 ≈ 2.9%, 32 axes would be needed for 90%, and PCA would reduce nothing.

### 5.3 How we chose the features: 15 → 12 → 10

K-Means puts bookings with a small distance in the same cluster, and the distance adds up the squared difference of every
column. So a column with **big jumps** between its values can decide the clusters alone.

1. **15 features (Milestone 1).** The date columns were kept on one condition: the clusters must not be split by date.
2. **Remove the 3 date columns → 12 features.** With the dates, the clusters were mostly "2015" vs "2016/2017" (year difference between clusters 0.77; without dates 0.27). That is not a customer type. The Silhouette rose from 0.116 to 0.158 (k = 4).
3. **The 12 features gave strange clusters.** The best result was k = 3 with 85.7% of the bookings in one cluster. `Children` and `HasCompany` decided everything: they are almost always 0, so after scaling the jump from 0 to 1 is very large.
4. **Remove `Children` and `HasCompany` → 10 features.** The clusters became balanced, and each one has a clear meaning.

|  | With both columns (12) | Without them (10) |
|---|---|---|
| Best k | 3 | 5 |
| Silhouette ↑ | 0.317 | 0.164 |
| Davies–Bouldin ↓ | 1.211 | 1.747 |
| Calinski–Harabasz ↑ | 9,897 | 7,962 |
| Cluster sizes | 85.7% / 9.1% / 5.2% | 39.3% / 19.1% / 17.3% / 14.6% / 9.8% |
| Who decides the clusters | 2 columns | all columns |

*Table: K-Means after PCA with 12 and with 10 features (best k of 2 … 10)*

(One-off test on our laptop, 27 Nov 2026. The K-Means runs on the 15, 12 and 10 feature sets that the pipeline repeats are in `clustering_feature_test.csv`.)

> **Decision: 10 features.** The scores are higher with the two columns, but the result is two small groups and one big
> "everything else". `Children` and `HasCompany` only describe the groups afterwards, like the dates.

| Work | Method | Silhouette |
|---|---|---|
| GitHub project (vidushaathukorala) | K-Means, k = 4 | 0.21 |
| same project | Agglomerative | 0.18 |
| same project | DBSCAN | 0.24 |
| GitHub project (pesandu-pk) | K-Means, k = 3 | 0.26 |

*Table: Results of other projects on the same dataset*

Nobody found clearly separated clusters on this data. Dolnicar et al. (2018) explain that customer data rarely has natural
clusters; the segmentation is then called **constructive** and is judged by how useful and stable the groups are. A
master's thesis on Portuguese city hotels (Mendes) found that **lead time** is the main difference between booking groups,
as our clusters show too.

### 5.4 Evaluation measures

They are **internal**: there is no correct answer to compare with, so they grade the clusters using only the data. Code: `src/clustering/metrics.py`.

- **Silhouette (higher is better, −1 to 1).** Looks at each **point**. a = average distance to its own cluster, b = to the nearest other cluster: **(b − a) / max(a, b)**, averaged over a random sample of 5,000 points.
- **Davies–Bouldin (lower is better, from 0).** Looks at each **pair of clusters**: **(scatter i + scatter j) / distance between the centers**. The average of the worst pair of every cluster.
- **Calinski–Harabasz (higher is better, from 0).** Looks at **all clusters** at once: **[B / (k − 1)] / [W / (n − k)]**, B = dispersion between clusters, W = within clusters.

| Silhouette (Kaufman & Rousseeuw, 1990) | Meaning |
|---|---|
| 0.71 – 1.00 | strong structure |
| 0.51 – 0.70 | reasonable structure |
| 0.26 – 0.50 | weak structure, could be artificial |
| ≤ 0.25 | no substantial structure |

*Table: Meaning of the Silhouette values*

**Tuning rule.** Try every setting and keep the highest Silhouette, but only among valid results: at least 2 clusters
with ≥ 2% of the bookings each, no cluster above 90%, and for DBSCAN at most 25% noise. Without this rule, settings that put
98–100% of the bookings in one cluster and a few outliers in another would win (Agglomerative `average`, k = 3: Silhouette 0.70).
Such a "segment" is too small to be useful (Dolnicar et al., 2018).

### 5.5 Algorithm 1: K-Means

Code: `src/clustering/kmeans.py`.

1. **Choose k.** number of clusters
2. **Place k centers.** random or k-means++
3. **Assign.** each point joins the nearest center
4. **Move.** each center goes to the mean of its points
5. **Repeat 3–4.** until nothing changes; 10 starts, keep the best

**Search space:** `n_clusters` 2 … 10 × `init` {k-means++, random} = 18 runs. k starts at 2, because the Silhouette needs another cluster.

![K-Means: Silhouette and elbow (inertia) for each k](../outputs/figures/clustering_kmeans_k.png)

| k | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ |
|---|---|---|---|
| 2 | 0.142 | 2.292 | 9,046 |
| 3 | 0.143 | 1.998 | 8,553 |
| 4 | 0.153 | 1.927 | 8,125 |
| **5** | **0.164** | 1.747 | 7,962 |
| 6 | 0.152 | 1.707 | 7,662 |
| 7 | 0.153 | 1.698 | 7,138 |
| 8 | 0.148 | 1.697 | 6,812 |
| 9 | 0.149 | 1.622 | 6,544 |
| 10 | 0.147 | 1.647 | 6,210 |

*Table: K-Means: the three measures for each k*

> **Best: k = 5.** It has the highest Silhouette. Davies–Bouldin is best at k = 9 and Calinski–Harabasz at k = 2, so the
> measures do not agree on one k, another sign that the data has no strong natural clusters.

### 5.6 Algorithm 2: Agglomerative (hierarchical)

Code: `src/clustering/agglomerative.py`. No randomness: the same data always gives the same result.

1. **Start.** every point is its own cluster
2. **Measure.** distance between every two clusters
3. **Merge.** the two closest become one
4. **Repeat 2–3.** until k clusters are left

**Linkage** = how the distance between two clusters is measured:

- **complete.** The distance between the two farthest points.
- **average.** The average distance between all points of both clusters.
- **ward.** How much the scatter inside the clusters (W) increases if they are merged.

**Memory.** The distance between every two points must be kept: 0.1 GB for 5,000 bookings, about 11 GB for all 53,042. A 16 GB
laptop cannot run the tuning, so we used Google Colab and **all 53,042 bookings**.

**Search space:** `n_clusters` 2 … 8 × `linkage` {ward, complete, average} = 21 runs (`clustering_agglomerative_tuning.csv`).

> **Best: k = 2, ward** (Silhouette 0.163), the same as the default. Tuning confirmed that the default was already the best valid setting.

- `complete` and `average` reach up to 0.70 only by putting almost all bookings in one cluster, so the tuning rule rejects them.
- The two clusters are **81% / 19%**. The 19% are mostly solo travellers (1 adult, short lead time, lower price). `Adults` is
  almost always 2, so the jump to 1 is large after scaling: an easy split, not a rich segmentation.

**Dendrograms.** They draw the merge steps as a tree; choosing k is like cutting the tree where it has k branches. Both show
only the last 30 merges.

<!-- figs:2 -->

![Ward on 5,000 random bookings](../outputs/figures/clustering_dendrogram.png)

![BIRCH + Ward on all 53,042 bookings](../outputs/figures/clustering_dendrogram_birch.png)

**BIRCH** (Zhang et al., 1996) makes the tree of all bookings possible: it reads the data once, puts very close bookings
(threshold 1.5) into 359 small subclusters, and Ward then runs on the subcluster centers. It takes under a second.

### 5.7 Algorithm 3: DBSCAN

Code: `src/clustering/dbscan.py`. A cluster is a **crowded area**; points that stand alone are noise. k is not given: the
number of clusters comes out by itself.

1. **Circle.** radius eps around every point
2. **Core point.** at least min_samples inside
3. **Cluster.** cores that reach each other
4. **Border point.** joins the core that reaches it
5. **Noise.** all the others

![k-distance plot (red line = chosen eps)](../outputs/figures/clustering_dbscan_k_distance.png)

- **min_samples:** a common rule is 2 × dimensions (Schubert et al., 2017). 10 dimensions → about 20, so we tried 10, 20, 30, 50.
- **eps:** from the k-distance plot. The line stays low, then rises suddenly: before the bend a point is inside a crowd, after it
  the point is alone. The bend is around 1.4 – 2.0, so we tried 0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2.
- **eps too small** → many tiny clusters and much noise. **eps too big** → one huge cluster.

**Search space:** 9 values of eps × 4 of min_samples = 36 runs (`clustering_dbscan_tuning.csv`). The Silhouette is computed
without the noise points.

> **Best: eps = 1.4, min_samples = 20** → 4 clusters (71%, 19%, 8%, 0.3%) and 1.9% noise. The default eps = 0.5 made 946 tiny
> clusters and 20.5% noise. Settings with eps ≥ 1.8 were rejected: almost everything connects into one cluster.

**Sample or all rows?** We tested the same settings on all bookings (12-feature version, `min_samples` = 30, on our laptop, 27 Nov 2026):

| eps | Time | Clusters | Noise | Biggest cluster | Silhouette |
|---|---|---|---|---|---|
| 1.2 | 16.7 s | 9 | 5.1% | 64.8% | 0.191 |
| 1.6 | 30.8 s | 9 | 1.9% | 63.3% | 0.190 |
| 2.0 | 45.6 s | 4 | 0.7% | 86.0% | 0.198 |
| 2.2 | 56.9 s | 3 | 0.4% | 94.9% | 0.405 |

*Table: DBSCAN on all bookings for four values of eps*

With eps = 1.2, a sample of 10,000 gave 6 clusters and 16% noise, all rows gave 9 and 5%. More points mean more neighbors in
every circle, so settings tuned on a sample do not carry over. A run takes under a minute, so **DBSCAN runs on all 53,042 bookings**.

### 5.8 Results: untuned vs tuned

<!-- chart:clu_sil:Silhouette of the clustering algorithms before and after tuning (longer is better) -->

| Algorithm | Stage | Settings | Clusters | Noise | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ |
|---|---|---|---|---|---|---|---|
| K-Means | untuned | k = 8 | 8 | 0% | 0.148 | 1.697 | 6,812 |
| **K-Means** | **tuned** | k = 5 | 5 | 0% | **0.164** | **1.747** | **7,962** |
| Agglomerative | untuned | k = 2, ward | 2 | 0% | 0.163 | 1.876 | 7,503 |
| Agglomerative | tuned | k = 2, ward (same) | 2 | 0% | 0.163 | 1.876 | 7,503 |
| DBSCAN | untuned | eps 0.5, min 5 | 946 | 20.5% | 0.050 | 1.224 | 281 |
| DBSCAN | tuned | eps 1.4, min 20 | 4 | 1.9% | 0.160 | 1.801 | 4,542 |

*Table: Clustering: untuned and tuned algorithms (`clustering_baseline_vs_tuned.csv`)*

(`clustering_baseline_vs_tuned.csv`. Bold = best among the **tuned** models, which are the ones compared.)

**How the final model is chosen** (`pick_final_model` in `src/clustering/metrics.py`): the tuned model that is best in **at
least 2 of the 3 measures** wins. In a tie, each measure is standardized (Davies–Bouldin flipped) and the highest average wins.
Three measures that look from different sides are more reliable than the Silhouette alone.

> **Selected: K-Means, k = 5.** It is the best of the tuned models in all 3 measures, so no tie-break was needed. The three
> Silhouettes are very close (0.160–0.164); K-Means also gives the most useful segmentation, five balanced groups.

### 5.9 Two-dimensional view of the clusters

![PCA view, 5,000 random bookings, the three tuned algorithms](../outputs/figures/clustering_pca_2d.png)

![LDA projection of the final K-Means clusters, all 53,042 bookings](../outputs/figures/clustering_lda_2d.png)

- **PCA view:** PC1 and PC2, 40% of the information. PCA does not know the clusters, so it shows the data as it is.
  A random sample is used, because 53,042 dots become one blob.
- **LDA projection:** uses the cluster numbers to find the view where the clusters are most apart, on **all** bookings.
- The clusters always look more separated with LDA. It shows *how* they differ; it is not proof that they are well separated
  (the 3 measures do that).
- All three algorithms run on the 10 components, not on these 2 axes.

### 5.10 The five groups

<!-- table:groups -->

| Group | Share | Lead time (days) | Price (ADR) | Adults | Nights | Children* | Company* | Cancel rate* | Peak month* |
|---|---|---|---|---|---|---|---|---|---|
| Typical bookings | 39.4% | 44 | 98 | 2.0 | 2.7 | 0.06 | 2% | 26% | March |
| Higher price | 19.1% | 66 | 168 | 2.4 | 3.0 | 0.38 | 0% | 35% | August |
| Solo travellers | 17.3% | 35 | 93 | 1.0 | 2.2 | 0.07 | 23% | 19% | May |
| Early planners | 14.6% | 223 | 99 | 1.9 | 3.2 | 0.09 | 1% | 41% | July |
| Long stays | 9.6% | 97 | 109 | 2.0 | 7.3 | 0.13 | 1% | 40% | August |

*Table: Profile of the five customer groups; the starred columns only describe them*

\* Post-hoc only: not used to build the clusters (`clustering_cluster_profiles.csv`). Each group is named after the feature
where it differs most from the average booking.

**What the hotel can do**

- **Early planners.** Book 7 months ahead and cancel most (41%): ask for a deposit or stricter cancellation rules, plan overbooking.
- **Higher price.** More guests and the most children: family rooms and offers in summer.
- **Solo travellers.** 1 adult, book late, cancel least, 23% are company bookings: business offers.
- **Long stays.** 7+ nights: discounts for longer stays.
- **Typical bookings.** Standard marketing.

### 5.11 Limitations

- **Weak structure.** Silhouette 0.164 is in the "no substantial structure" range. This is a **constructive** segmentation,
  judged by how useful and balanced the groups are; other projects on this dataset got 0.18–0.26.
- **Outliers were kept.** Long stays (up to 34 week nights) and very early bookings (up to 629 days) are real and form real
  groups. Only about 160 bookings (0.3%) are more than 6 standard deviations above the mean in any feature.
- **Scaling.** Robust scaling (median and IQR) gave a similar quality (best Silhouette 0.186), but it kept rising up to
  k = 10, so there was no clear best k. StandardScaler gave a clear peak at k = 5 and is the scaling of the shared pipeline.
- **Memory.** Agglomerative on all bookings needs a High-RAM machine, so the clustering runs on Google Colab.
- **2D plots** show only part of the information, so some overlap in them may not exist in 10 dimensions.

## 6. Final model comparison and selection

### 6.1 One protocol per task

| | Regression | Classification | Clustering |
|---|---|---|---|
| Data | 41,861 train / 10,459 test (paid bookings) | 42,433 train / 10,609 test | all 53,042 bookings |
| Preprocessing | shared pipeline (median, scaler, one-hot) | same | same + PCA |
| Feature representation | 20 features → 58 columns | 21 features → 58 columns | 10 features → 35 columns → 10 components |
| Validation | 3-fold KFold on train | 5-fold stratified on train | internal measures on all rows |
| Tuning | RandomizedSearchCV, 20 settings, MAE | GridSearchCV, full grid, F1 | grid over k / linkage / eps, Silhouette with size rules |
| Selection rule | lowest tuned CV MAE | highest tuned CV F1 | best in ≥ 2 of 3 measures |
| Test | after the selection | after the selection | – |

*Table: Protocol of each task*

### 6.2 All models, baseline vs tuned

| Model | Stage | CV MAE ↓ | CV RMSE ↓ | CV R² ↑ | Test MAE ↓ | Test R² ↑ | Fit time (s) |
|---|---|---|---|---|---|---|---|
| Ridge | baseline | 15.955 | 22.474 | 0.679 | 15.991 | 0.672 | 0.14 |
| Ridge | tuned | 15.873 | 22.395 | 0.681 | 15.934 | 0.673 | 0.14 |
| Random Forest | baseline | 10.787 | 17.887 | 0.797 | 9.843 | 0.820 | 1.18 |
| Random Forest | tuned | 10.831 | 17.797 | 0.799 | 9.919 | 0.821 | 1.53 |
| XGBoost | baseline | 11.220 | 17.182 | 0.812 | 10.863 | 0.823 | 0.54 |
| **XGBoost** | **tuned → deployed** | **9.815** | **16.171** | **0.834** | **9.263** | **0.851** | 1.61 |

*Table: Regression: final comparison*

| Model | Stage | CV F1 ↑ | CV Recall ↑ | CV ROC-AUC ↑ | Test F1 ↑ | Test ROC-AUC ↑ | Fit time (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | baseline | 0.346 | 0.234 | 0.743 | 0.363 | 0.747 | 2.29 |
| Logistic Regression | tuned | 0.574 | 0.768 | 0.745 | 0.578 | 0.749 | 2.33 |
| Random Forest | baseline | 0.509 | 0.444 | 0.770 | 0.506 | 0.771 | 4.14 |
| **Random Forest** | **tuned → deployed** | **0.611** | **0.773** | **0.788** | **0.611** | **0.789** | 6.63 |
| XGBoost | baseline | 0.477 | 0.382 | 0.780 | 0.479 | 0.786 | 0.68 |
| XGBoost | tuned | 0.607 | 0.755 | 0.785 | 0.609 | 0.787 | 2.18 |

*Table: Classification: final comparison*

**Clustering:** the full untuned vs tuned table is in Section 5.8.

### 6.3 PCA and LDA summary

| Task | Models | Original | PCA | LDA | Decision |
|---|---|---|---|---|---|
| Regression (CV MAE ↓) | Ridge / RF / XGBoost | **15.96 / 10.79 / 11.22** | 21.40 / 13.17 / 14.26 | not applicable (no classes) | original |
| Classification (CV F1 ↑) | LR / RF / XGBoost | **0.574 / 0.611 / 0.607** | 0.561 / 0.579 / 0.588 | 0.566 / 0.534 / 0.562 | original |
| Clustering | all 3 algorithms | – | 10 components (91.1%) | only to draw the final clusters | PCA |

*Table: Effect of PCA and LDA in each task*

In the supervised tasks PCA and LDA removed information the models needed. In clustering PCA is useful: it reduces 35
columns to 10, removes noise directions and speeds up the distance computations.

### 6.4 Why these models

- **Regression: XGBoost.** Lowest CV MAE (9.82, about 9% lower than the best Random Forest, 10.79). The test confirms it: MAE 9.26, R² 0.851.
- **Classification: Random Forest.** Highest CV F1 (0.611). XGBoost is very close (0.607) but slightly lower on F1, recall, ROC-AUC and PR-AUC.
- **Clustering: K-Means, k = 5.** Best of the tuned models in all three measures, with five balanced groups that are easy to explain.

## 7. End-to-end application (CLI and GUI)

The application only **loads** saved artifacts (`artifacts/*.joblib`); it never retrains when it starts. The saved files
contain the whole fitted pipeline, so a new booking goes through exactly the same steps as the training data.

<!-- diagram:How the application handles a new booking -->

1. **New booking.** GUI form or JSON file
2. **Input checks.** impossible → refused with the reason
3. **Saved pipeline.** impute, scale, encode
4. **Saved models.** XGBoost, Random Forest, K-Means
5. **Answer.** price, cancellation, customer group

### 7.1 GUI (Streamlit, `app.py`)

![Page "Predict a booking": the three predictions update as soon as a field changes](images/gui_valid.png)

| Page | What it does | Requirement covered |
|---|---|---|
| Predict a booking | enter one booking; ADR, cancellation probability and customer group update at once; "Load a random test booking" shows the real values next to the predictions | regression and classification predictions |
| Dataset & EDA | size before/after cleaning, the 7 quality tables, the EDA figures of any column, first rows | dataset information and analysis results |
| Regression | selected model and best hyperparameters, baseline, tuning, PCA and test tables, 4 figures | model comparison, tuning results, evaluation |
| Classification | selected model, best hyperparameters, baseline, tuned, PCA/LDA and test tables, confusion matrix / ROC / PR figure | model comparison, tuning results, evaluation |
| Clustering | selected model, untuned vs tuned, tuning tables, group profiles, 7 figures | view the clustering analysis |
| Train / load models | shows which saved models are loaded; buttons to train again | train models or load saved artifacts |

*Table: Pages of the GUI*

### 7.2 CLI (`main.py`)

| Command | What it does |
|---|---|
| `python main.py analyze` | data quality tables + EDA figures |
| `python main.py train --task regression` | baseline, tuning, final fit, test, PCA |
| `python main.py train --task classification` | baseline, tuning, PCA/LDA, final model, test |
| `python main.py train --task clustering` | all 3 algorithms (same as `python main.py cluster`) |
| `python main.py cluster --inspect` | saved clustering results, no training |
| `python main.py predict --task regression` | ADR of the sample booking |
| `python main.py predict --task classification` | cancellation of the sample booking |
| `python main.py predict --task classification --json docs/sample_booking.json` | prediction for your own booking |
| `python main.py gui` | open the GUI |

*Table: Commands of the CLI*

### 7.3 Input validation

Code: `src/inference/validate.py`, used by the GUI and the CLI. A model returns a number for **any** input, even for five
children with no adult. So every booking is checked before a model sees it.

![An impossible booking: no prediction, and every problem is explained](images/gui_invalid.png)

- **Error: impossible booking.** No prediction. All problems are listed together, so the user can fix them in one go.
- **Warning: unusual booking.** It exists in H2, so the prediction is shown with a note that explains what is unusual.

| Check | Rule | Example that is refused |
|---|---|---|
| Guests | at least 1 guest, and at least 1 **adult** | 5 children, 0 adults |
| Nights | at least 1 night | 0 weekend + 0 week nights |
| Nights together | consecutive nights: every 7 have 2 weekend and 5 week nights | 8 weekend nights, 0 week nights |
| Date | the day exists in that month | 30 February |
| Week number | matches the date (H2 weeks start on Sunday) | 15 July in week 5 |
| Waiting list | not longer than the lead time | booked 5 days ahead, waited 60 |
| Price | above 0; 0 only for the Complementary segment | Online TA with ADR = 0 |
| Range | inside the values the models learned from (e.g. Adults 0–4, Children 0–3, Babies 0–2, LeadTime 0–629, ADR up to 510) | 50 adults, −1 nights |
| Type and category | whole numbers; categories that exist in H2; no missing field | "two" adults, Meal = Pizza |

*Table: Input validation rules*

**Warnings:** more than 5 guests; previous bookings but not marked as a repeated guest (and the opposite); a travel-agent
segment with no agent; a Complementary booking that has a price; the ADR model asked about a free stay.

- **The week number follows the date.** When the month or day changes in the GUI, the week number is updated automatically.
- **The rules were checked on the real data.** No cleaned H2 booking breaks the date, week, nights or waiting-list rules. In total
  481 of 53,042 (0.9%) would be refused as new input: 263 with a price of 0 outside Complementary, 219 with children but no adult, and
  2 with 9 or 10 babies (some break two rules). They stay in the training data as the hotel recorded them; only new input is stricter.
- **Tested:** `tests/test_validation.py` has 33 checks, one for each case above.

## 8. Reproduction

From the repository root, with **Python 3.11** and the virtual environment active. Seed 42 everywhere: the same commands give the same tables.

1. **Install.** `python -m pip install -r requirements.txt`
2. **Create the two deployed supervised models** from the saved best settings (about 1 minute). `python -m src.regression.final_fit` and `python -m src.classification.final_model`
3. **Open the application.** `python main.py gui`
4. **Run the automatic checks.** `python -m pytest` runs 43 tests: data, leakage lists, preprocessing, inference and input validation.

| Command | Output | Time |
|---|---|---|
| `python main.py analyze` | `outputs/tables/*.csv`, `outputs/figures/<column>_*.png` | about 1 min |
| `python -m src.features.selection` | checks the feature lists (no leakage column, no target) | seconds |
| `python -m src.preprocessing.pipeline` | checks the preprocessing (no missing values after it) | seconds |
| `python main.py train --task regression` | `outputs/regression_*`, 4 figures, 3 saved models | about 5 min |
| `python main.py train --task classification` | `outputs/tables/classification_*`, 2 figures, 1 saved model | about 20 min |
| `python main.py train --task clustering` | `outputs/tables/clustering_*`, 7 figures, `artifacts/clustering/` | about 1 h, 25 GB RAM (Google Colab High-RAM) |

*Table: Commands that reproduce every result*

> **Saved models.** `artifacts/` is **not** in the submitted ZIP, as the specification asks. The commands above create it again.

## 9. Team contributions

Taken from the GitHub commit history (`git shortlog`, `git log`). Work done in pairs on one laptop was pushed from one
account; the partner is named in the same row.

| Member | Main contributions in the repository |
|---|---|
| Ahmed Khaled Elraiany (A7MAD273) | repository setup and README; data loading (`load_data.py`), cleaning (`clean.py`), train/test split (`split.py`), feature selection (`selection.py`), shared preprocessing pipeline; clustering DBSCAN, feature test, plots and pipeline; classification inference (`predict_classification.py`); `main.py` CLI; Streamlit GUI (`app.py`) and input validation (`validate.py`); report integration |
| Tervina Samir (Tervinasamir65) | EDA plots for every column (`eda_plots.py`) and figures; clustering preprocessing, metrics, K-Means and Agglomerative; clustering feature list |
| Mahmoud Adel (Mahmoud-Adel793) | data quality checks (`quality.py`) and `data_quality_notes.md`; the regression task (with Juliana Hany): dataset, baseline, tuning, final fit, test evaluation, PCA experiment, inference script, regression report |
| Mohamed Ashraf (m7md19006-eng) and Omar Kashef (omarkashef2005-prog) | the full classification task, done together (pair work, pushed from Mohamed Ashraf's account): baseline models, GridSearchCV tuning, PCA and LDA comparison, final model and test evaluation |
| Juliana Hany (julianasaad77-cyber) | the regression task together with Mahmoud Adel |

*Table: Contributions of each member*

## 10. Requirements checklist

Where each requirement of the project specification is covered.

| Spec. | Requirement | Where |
|---|---|---|
| 2–3 | H2.csv only, 79,330 × 31, not merged with H1 | 1.1 |
| 4 | Exact source labels, renaming documented | Overview, 1.7 |
| 5 | Modular Python, fixed seeds, saved artifacts, inference without retraining | 7, 8 |
| 6 | Types, duplicates, missing and unusual values, cardinality, ranges | 1.2 |
| 6 | Exploratory plots, skew and outliers | 1.3 |
| 6 | Encoding, scaling, justified features, pipelines, split + CV | 1.5 – 1.7 |
| 7 | ADR regression: 3 models, MAE / RMSE / R², CV and test results | 3 |
| 8 | IsCanceled classification: 3 models, all required metrics, confusion matrix, CV and test results | 4 |
| 9 | PCA with explained variance; supervised models with and without PCA | 3.4, 4.5 |
| 9 | LDA; original vs PCA vs LDA for a classifier | 4.5 |
| 10 | 3 clustering algorithms, untuned and tuned, justified features and k | 5.3 – 5.8 |
| 10 | Silhouette, Davies–Bouldin, 2D view, dendrogram, interpretation | 5.4 – 5.10 |
| 11 | Search spaces, optimization metric and best configuration of every model | 3.2, 4.3, 5.5 – 5.7 |
| 12 | Same protocol, baseline vs tuned for every model, selection criterion, times | 6 |
| 13 | Application with all 8 required functions | 7.1, 7.2 |
| 16 | Leakage audit: risks per task, reason for each feature, separation of stages | 2 |
| 17 | README, dependencies, evaluation tables and figures, reproduction commands | 8 |
| 18 | GitHub link and contributions of every member | cover, 9 |

*Table: Where each requirement of the specification is covered*

## 11. References

- António, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/
- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
- Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics*, 3(1), 1–27.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD 2016*.
- Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE TPAMI*, 1(2), 224–227.
- Dolnicar, S., Grün, B., & Leisch, F. (2018). *Market Segmentation Analysis*. Springer.
- Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *KDD 1996*.
- Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data*. Wiley.
- Kuhn, M., & Johnson, K. (2013). *Applied Predictive Modeling*. Springer (near-zero variance rule, caret `nearZeroVar`).
- Mendes, L. S. (ISCTE). Master's thesis on segmentation of Portuguese hotels. https://repositorio.iscte-iul.pt/bitstream/10071/22208/4/master_luma_salman_mendes.pdf
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
- pesandu-pk, hotel-booking-ml-analysis (GitHub). https://github.com/pesandu-pk/hotel-booking-ml-analysis
- Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
- Schubert, E., Sander, J., Ester, M., Kriegel, H.-P., & Xu, X. (2017). DBSCAN revisited, revisited. *ACM TODS*, 42(3).
- vidushaathukorala, Hotel-booking-ml-analysis (GitHub). https://github.com/vidushaathukorala/Hotel-booking-ml-analysis
- Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *JASA*, 58(301), 236–244.
- Zhang, T., Ramakrishnan, R., & Livny, M. (1996). BIRCH: an efficient data clustering method for very large databases. *SIGMOD 1996*.
