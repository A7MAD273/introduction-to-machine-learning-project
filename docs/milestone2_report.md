# CSE382 Final Project Report

**City Hotel Booking Demand (H2): Regression, Classification and Clustering**

CSE382 – Introduction to Machine Learning, Milestone 2 (complete end-to-end project).

| Name | Student ID | GitHub username | Task |
|---|---|---|---|
| Ahmed Khaled Mohamed Abdullfatah Elraiany | 23p0364 | A7MAD273 | Classification, Clustering |
| Tervina Samir Bishay Fahem | 23p0363 | Tervinasamir65 | Clustering |
| Omar Kashef Ibrahim Said Labeb | 23P0298 | omarkashef2005-prog | Classification (with Mohamed Ashraf) |
| Mohamed Ashraf Salem Handok | 23p0377 | m7md19006-eng | Classification (with Omar Kashef) |
| Mahmoud Adel Kamal Essa | 23p0421 | Mahmoud-Adel793 | Regression |
| Juliana Hany Saad El Deen Waheeb | 23p0267 | julianasaad77-cyber | Regression |

GitHub repository: https://github.com/A7MAD273/introduction-to-machine-learning-project

## Contents

1. Data understanding and preprocessing
2. Leakage audit
3. Task A – Regression (ADR)
4. Task B – Classification (IsCanceled)
5. Task C – Clustering
6. Final model comparison and selection
7. End-to-end application (CLI and GUI)
8. Reproduction commands
9. Team contributions
10. References

**Summary of the deployed models**

| Task | Target | Selected model | Selection rule | Main result |
|---|---|---|---|---|
| Regression | ADR | XGBoost (tuned) | lowest tuned CV MAE | test MAE 9.26, R² 0.851 |
| Classification | IsCanceled | Random Forest (tuned) | highest tuned CV F1 | test F1 0.611, ROC-AUC 0.789 |
| Clustering | – | K-Means, k = 5 | best in ≥ 2 of 3 internal measures | Silhouette 0.164, 5 segments |

All column names in this report and in the code are the **exact source labels** of the dataset (Section 4 of the
specification, e.g. `LeadTime`, `ADR`). No column was renamed. The only new column is `HasCompany` (Section 1.7).

---
## 1. Data understanding and preprocessing

### 1.1 Dataset

- Source: Hotel Booking Demand datasets, City Hotel file **H2.csv** only (António, Almeida & Nunes, 2019). H1 is not used.
- **79,330 bookings × 31 columns**, arrivals from 1 July 2015 to 31 August 2017.
- `src/data/load_data.py` reads the file, removes the padding spaces in text values (e.g. `"HB       "` → `"HB"`),
  turns the text `"NULL"` into a real missing value, and stops with an error if the shape is not (79,330, 31).

### 1.2 Data quality

Code: `python -m src.data.quality` → 7 tables in `outputs/tables/`. Notes: `docs/data_quality_notes.md`.

**Types** (`column_types.csv`): 16 integer columns, 2 decimal columns (`ADR`, and `Children` only because it has
4 missing values) and 13 text columns. `Agent` and `Company` are numbers in the file but they are **IDs**, so they are
treated as categories. `ReservationStatusDate` is a date stored as text.

**Duplicates** (`duplicates.csv`): **25,902 rows (32.65%)** are exact copies of another row.
The file has no booking ID, so we cannot prove that two equal rows are the same booking. But if a copy lands in the
train set and the other in the test set, the test score looks better than it really is. 65.8% of the removed copies
were canceled bookings (many group bookings entered row by row), so keeping them would also distort the cancel rate.

**Missing values** (`missing_values.csv`):

| Column | Missing | % | Meaning | Handling |
|---|---|---|---|---|
| Company | 75,641 | 95.35 | booking not made through a company | replaced by the flag `HasCompany` (0/1) |
| Agent | 8,131 | 10.25 | booking made directly, no travel agent | filled with the category "None" (a real group) |
| Country | 24 | 0.03 | unknown | column removed (leakage, Section 2) |
| Children | 4 | 0.01 | not recorded | filled with the median (0), learned on train only |

**Unusual values** (`unusual_values.csv`, raw data): 167 bookings with no guests, 331 with zero nights,
1,208 with ADR = 0, 1 with ADR = 5,400 (the next highest is 510), 390 with no adults,
2,704 booked more than a year ahead, 7 stays longer than 30 nights.

**Cardinality** (`cardinality.csv`): `Agent` 223 values, `Company` 207, `Country` 166, `ReservationStatusDate` 864.
All other text columns have 12 or fewer values, so one-hot encoding is fine for them.

**Ranges** (`summary_statistics.csv`, raw data):

| Column | Min | Median | Mean | Max |
|---|---|---|---|---|
| LeadTime (days) | 0 | 74 | 109.7 | 629 |
| ADR | 0 | 99.9 | 105.3 | 5,400 |
| StaysInWeekNights | 0 | 2 | 2.2 | 41 |
| StaysInWeekendNights | 0 | 1 | 0.8 | 16 |
| Adults | 0 | 2 | 1.9 | 4 |
| DaysInWaitingList | 0 | 0 | 3.2 | 391 |

### 1.3 Exploratory analysis: skewed variables and outliers

Code: `python -m src.data.eda_plots` draws every column (histogram, boxplot, violin and Q-Q plot for numbers;
bar and pie chart for categories; correlation bars) → `outputs/figures/<column>_*.png`.
Skewness and IQR outliers of every number column: `outputs/tables/skew_and_outliers.csv`.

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

![ADR before cleaning: the single value 5,400 stretches the whole axis](../outputs/figures/ADR_numeric.png)

![LeadTime: right-skewed, many bookings close to arrival](../outputs/figures/LeadTime_numeric.png)

**What we did with skew and outliers:**

- The IQR rule is not used to delete rows. For ADR it would remove 2,490 bookings (4.7%), mostly real summer prices,
  and it would use the test rows to decide. Only the impossible value ADR = 5,400 is removed (rule ADR ≤ 1000).
- Long stays and very early bookings are real bookings, so they are kept (they even form clusters, Section 5).
- Skewed inputs are not transformed: the tree models (Random Forest, XGBoost) do not need it, and the target ADR is
  only mildly skewed after cleaning (skew 0.78), so MAE stays in price units.
- Near-zero columns (Babies, PreviousCancellations, …) are kept for the supervised tasks but removed from clustering,
  where they would dominate the distances (Section 5.3).

### 1.4 Cleaning

Code: `src/preprocessing/clean.py`. Fixed rules only (nothing is learned from the data), applied **before** the split.

| Step | Rows removed | Rows left |
|---|---|---|
| Raw file | – | 79,330 |
| Remove exact duplicates | 25,902 | 53,428 |
| Remove bookings with no guests or zero nights, and ADR > 1000 | 386 | **53,042** |

- Kept on purpose: ADR = 0 (722 rows; 459 are "Complementary" free stays), bookings with children but no adults,
  stays longer than 30 nights.
- Cancel rate: 41.7% before cleaning, **30.2%** after.

### 1.5 Train / test split and validation strategy

Code: `src/data/split.py`.

- **80% train (42,433) / 20% test (10,609)**, `random_state = 42`, stratified on `IsCanceled` (30.2% canceled in both).
- The same split is used by regression and classification, so no test booking is ever seen in training by any task.
- **Validation = cross-validation on the train set** (train/test + CV, which the specification allows).
  CV is used for the baselines, for tuning and for choosing the final model.
- The test set is used **once per task**, after the final model was chosen.
- Clustering has no target and no test set: it uses all 53,042 bookings.
- One seed (42) is used everywhere (`config.yaml`).

### 1.6 Preprocessing pipeline

Code: `src/preprocessing/pipeline.py`, `build_preprocessor()`.

| Column type | Step 1 | Step 2 |
|---|---|---|
| Numbers | fill missing with the **median** | `StandardScaler` (mean 0, std 1) |
| Categories | fill missing with **"None"** | `OneHotEncoder`; categories in < 1% of training rows are grouped into one "infrequent" column |

- Scaling is needed for Ridge, Logistic Regression, PCA, LDA and the distance-based clustering; it does not change the
  tree models.
- Grouping rare categories keeps the number of columns small (e.g. `Agent`: 215 IDs → 8 kept + 1 group).
- The preprocessor is **unfitted** and is placed **inside** each model's scikit-learn `Pipeline`. So in every
  cross-validation fold it is fitted on the training part only, and the saved model file contains the fitted
  preprocessing too (the same steps run at inference).
- Output columns: regression 58, classification 58, clustering 35 (10 features).

### 1.7 Feature selection and engineering

Code: `src/features/selection.py` (the three feature lists and `add_features()`).
Run `python -m src.features.selection` to check that no target and no leakage column is in any list.

**Engineered feature:** `HasCompany = 1 if Company is not missing else 0`. `Company` is 95% empty and has 207 IDs;
the flag keeps its information in one column (company bookings cancel 12% vs 31%).

**Decision for all 31 columns** (✔ used, ✖ not used; numbers from the cleaned data; the reasons for ✖ are explained
in Section 2):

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

**Totals:** regression **20** features, classification **21** (the 20 + `ADR`), clustering **10**.
Columns with a weak effect alone (e.g. `ArrivalDateDayOfMonth`) are kept in the supervised tasks: they are known at the
prediction point and the tree models can combine them with other columns.

---
## 2. Leakage audit

Leakage means that the model uses information it would **not have** at the moment it is used, so the scores look
better than they will be in real use. We checked three kinds: **direct** (a column that is or contains the answer),
**timing** (a column that is filled or changed after the prediction point) and **process** (information from the
validation or test rows reaching training through cleaning, preprocessing, tuning or evaluation).

### 2.1 Prediction and analysis points

| Task | Point in the booking lifecycle | Why |
|---|---|---|
| Regression (ADR) | the moment the booking is **confirmed** | the hotel wants to estimate the price of a new booking |
| Classification (IsCanceled) | the moment the booking is **confirmed** | the hotel can then ask for a deposit, plan overbooking or contact the guest |
| Clustering | **booking time** | segments should describe bookings as they arrive, not their outcome |

**Rule for every column:** keep it only if it is surely known at that point, does not reveal the answer, and is not a
copy of another column.

### 2.2 Direct and timing leakage: removed columns

| Column | Problem | Evidence (cleaned data) | Reg | Clf | Clu |
|---|---|---|---|---|---|
| ReservationStatus | **is** the outcome | Check-Out = 0% canceled, Canceled / No-Show = 100% canceled | ✖ | ✖ | ✖ |
| ReservationStatusDate | set when the booking ends (cancellation or check-out date) | Check-Out: arrival + length of stay (median 3 days after arrival); Canceled: before arrival (median 36 days before) | ✖ | ✖ | ✖ |
| IsCanceled | outcome in the future | – | ✖ | target | ✖ |
| AssignedRoomType | decided at check-in; a canceled booking never gets a room | assigned ≠ reserved → only 5% canceled (vs 30%) | ✖ | ✖ | ✖ |
| RequiredCarParkingSpaces | usually asked at arrival | bookings with a parking space: **0%** canceled | ✖ | ✖ | ✖ |
| BookingChanges | keeps growing after the booking is made | 17% canceled with changes vs 33% without | ✖ | ✖ | ✖ |
| TotalOfSpecialRequests | keeps growing after the booking is made | 22% vs 39% canceled | ✖ | ✖ | ✖ |
| Country | may be filled or corrected at check-in | Portugal 38% canceled vs 28% for the others | ✖ | ✖ | ✖ |

The evidence column shows why these columns are dangerous: they would make the classifier look very good
(e.g. "parking requested → not canceled"), but only because the guest had already arrived.

### 2.3 Indirect risks we checked

| Risk | What we found | Decision |
|---|---|---|
| **DepositType "Non Refund"** is 97.2% canceled (844 bookings) | the deposit type is chosen **when the booking is made**. These bookings are 60% Groups and 32% Offline TA/TO, median lead time 198 days (vs 50 for No Deposit) → agencies blocking rooms and releasing them | kept: known at the prediction point; a real pattern of this hotel, not future information |
| **DaysInWaitingList** | counts days **before** confirmation | kept; it ends at our prediction point (the most debatable feature, so stated explicitly) |
| **ADR as input of the classifier** | the price is agreed when the booking is made | kept for classification; it is the target of regression only |
| **ArrivalDateYear** | not leakage, but 2015–2017 never repeat; with a random split it looks useful only because the same years are in train and test | removed (it cannot generalize to future years); month and week number repeat every year, so they are kept |
| **Duplicate rows** | the same booking could be in train and test | removed **before** the split (Section 1.4) |
| **IsCanceled used to stratify the split** | it only decides which row goes to train or test; it is never an input of the regression model | allowed; it gives the same 30.2% cancel rate in both sets |
| **ADR = 0 filter (regression)** | a fixed rule (`ADR > 0`), nothing learned from the data | applied to train and test separately |
| **Columns derived from the target** | e.g. total revenue = ADR × nights | none created |

### 2.4 Leakage risks per task

**Regression (ADR).** The main risk is using columns that are filled after confirmation (assigned room, changes,
special requests, parking) or the outcome (`IsCanceled`, `ReservationStatus`): a canceled booking may get a different
price record. All are removed. No column computed from ADR is used.

**Classification (IsCanceled).** This task has the strongest risk, because many columns change when a booking is
canceled or checked in. `ReservationStatus` equals the label; `AssignedRoomType`, `RequiredCarParkingSpaces`,
`BookingChanges`, `TotalOfSpecialRequests` and `Country` are filled or changed only for guests who arrive.
All are removed. `DepositType` was checked and kept (Section 2.3).

**Clustering.** The risk is that a column encodes an outcome, so the segments become "canceled vs not canceled"
instead of booking types. `IsCanceled`, `ReservationStatus`, special requests and all after-booking columns are not
used to build the clusters. They are used only **after** clustering to describe the groups (descriptor variables,
Dolnicar et al., 2018). The clustering hyperparameters are chosen with internal measures only (Silhouette,
Davies–Bouldin, Calinski–Harabasz); the labels are never used to choose them.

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
| Final evaluation | **test set, once** | after the choice; never used to change a setting |
| Inference | saved pipeline | `joblib.load`, no refitting |

---
## 3. Task A – Regression (ADR)

Code: `src/regression/`. Outputs: `outputs/regression_*.csv / .json`, figures in `outputs/figures/regression_*.png`.

### 3.1 Goal, prediction point and scope

- **Goal:** predict the ADR (average price per night) of a booking.
- **Prediction point:** the moment the booking is confirmed (Section 2.1).
- **Scope:** paid bookings only (ADR > 0). Free or complimentary stays have a price of zero by arrangement, not by
  market, so they do not answer the question "what will this booking cost per night?".

### 3.2 Data

| Stage | Rows |
|---|---|
| After cleaning (Section 1.4) | 53,042 |
| Train / test (shared split, Section 1.5) | 42,433 / 10,609 |
| After removing ADR = 0 (this task only) | **41,861 / 10,459** |

- The train set had 572 rows with ADR = 0 (no negative values). 356 of them are in the Complementary segment, where
  93.2% of bookings have ADR = 0. The rule is fixed, so it is applied to train and test without leakage.
- ADR in the train set: mean 111.8, median 106, skew 0.78, maximum 510. The target is not transformed, so errors
  stay in price units.
- **20 features** (Section 1.7): LeadTime, ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth,
  StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, Meal, MarketSegment, IsRepeatedGuest,
  PreviousCancellations, PreviousBookingsNotCanceled, ReservedRoomType, DepositType, Agent, HasCompany,
  DaysInWaitingList, CustomerType → **58 columns** after preprocessing.

### 3.3 Models and experimental protocol

| Model | Family | Why |
|---|---|---|
| Ridge | linear (L2-regularized linear regression) | simple, fast reference |
| Random Forest | ensemble – bagging of trees | non-linear, handles interactions |
| XGBoost | ensemble – gradient boosting | usually the strongest on tabular data |

- Same protocol for every model: the shared preprocessing inside a `Pipeline`, **3-fold KFold** (shuffle, seed 42)
  on the train set, the same folds for every model. 3 folds keep the random search fast (60 searches × 3 fits).
- Metrics: **MAE**, **RMSE**, **R²**, and the fit time.
- **Baseline:** library defaults, only `random_state = 42` fixed (`src/regression/baseline.py`).
- **Tuning:** `RandomizedSearchCV`, 20 random settings per model, **optimized for MAE** (`src/regression/tune.py`).
  MAE is the main metric because it is in price units and is less affected by a few very expensive bookings than RMSE.

**Search spaces and best configurations** (`outputs/regression_best_params.json`):

| Model | Search space | Best configuration |
|---|---|---|
| Ridge | alpha: log-uniform 0.01 – 100 | alpha = 0.012 |
| Random Forest | n_estimators 100–399, max_depth {None, 10, 20, 30}, min_samples_split 2–10, min_samples_leaf 1–5, max_features {1.0, 0.5, 0.3} | 154 trees, max_depth 30, min_samples_split 4, min_samples_leaf 1, max_features 1.0 |
| XGBoost | n_estimators 200–699, max_depth 3–10, learning_rate log-uniform 0.02–0.3, subsample 0.6–1.0, colsample_bytree 0.5–1.0, min_child_weight 1–10 | 648 trees, max_depth 8, learning_rate 0.099, subsample 0.75, colsample_bytree 0.83, min_child_weight 3 |

### 3.4 Baseline vs tuned (3-fold CV on the train set)

(`outputs/regression_baseline.csv`, `outputs/regression_tuning.csv`)

| Model | Stage | CV MAE ↓ | CV RMSE ↓ | CV R² ↑ | Fit time (s) |
|---|---|---|---|---|---|
| Ridge | baseline | 15.955 | 22.474 | 0.679 | 0.14 |
| Ridge | tuned | 15.873 | 22.395 | 0.681 | 0.14 |
| Random Forest | baseline | 10.787 | 17.887 | 0.797 | 1.18 |
| Random Forest | tuned | 10.831 | 17.797 | 0.799 | 1.53 |
| XGBoost | baseline | 11.220 | 17.182 | 0.812 | 0.54 |
| XGBoost | **tuned** | **9.815** | **16.171** | **0.834** | 1.61 |

Search time: Ridge 10.6 s, Random Forest 93.5 s, XGBoost 64.4 s.

- **Ridge** is the weakest: ADR does not depend linearly on the inputs (season × room type × number of guests).
  Its only parameter changes almost nothing.
- **Random Forest** did not improve (MAE 10.787 → 10.831, inside the fold-to-fold noise); RMSE and R² improved
  slightly. The defaults (fully grown trees) were already good, and 20 random settings did not find a clearly better
  one. We report this as it is.
- **XGBoost** gained the most (MAE 11.22 → 9.82), because its default depth and learning rate are not ideal here.
- An MAE of about 9.8 means an average error of about 10 per night, against a mean ADR of about 112.

### 3.5 PCA experiment

Code: `src/regression/pca_experiment.py`. PCA is fitted on the preprocessed train data, inside the `Pipeline`.

- Explained variance: PC1 15.0%, PC2 8.6%, PC3 7.6%. **17 components** reach 90%, **24** reach 95%, 36 reach 99%.
- **24 components (95%)** were kept: a common threshold that removes 34 of 58 columns while keeping most of the variance.

![Regression: cumulative explained variance of PCA](../outputs/figures/regression_pca_variance.png)

**With vs without PCA** (3-fold CV, default model settings):

| Model | Features | CV MAE | CV RMSE | CV R² | Fit time (s) |
|---|---|---|---|---|---|
| Ridge | original (58 columns) | **15.955** | **22.474** | **0.679** | 1.7 |
| Ridge | PCA 95% (24 components) | 21.398 | 28.893 | 0.470 | 1.7 |
| Random Forest | original | **10.787** | **17.887** | **0.797** | 5.6 |
| Random Forest | PCA 95% | 13.174 | 20.704 | 0.728 | 49.1 |
| XGBoost | original | **11.220** | **17.182** | **0.812** | 0.6 |
| XGBoost | PCA 95% | 14.262 | 21.085 | 0.718 | 0.9 |

- PCA made **all three models worse**, so the deployed model uses the original features.
- Most columns are one-hot indicators of different categories, so there is little redundancy to compress
  (24 of 58 components are needed for 95%).
- PCA keeps variance, not the information about ADR: low-variance directions (rare room types) can matter for price.
- Trees split on single meaningful columns (e.g. "room type = G"); PCA mixes all columns, so these splits are lost.
  Random Forest also became 9× slower because every component is continuous.
- LDA is a classification method (it needs classes), so it is not applied to the ADR regression.

### 3.6 Model selection

**Rule:** the tuned model with the **lowest CV MAE** on the train set (ties: RMSE, then R²).
**Selected: XGBoost** (CV MAE 9.815). The choice is saved in `outputs/regression_selected.json`, and the inference code
reads the model name from that file (nothing is hard-coded).

### 3.7 Final test (used once)

`src/regression/evaluate.py`, after the selection; 10,459 paid test bookings (`outputs/regression_final_test.csv`):

| Model | Baseline MAE | Tuned MAE | Baseline RMSE | Tuned RMSE | Baseline R² | Tuned R² |
|---|---|---|---|---|---|---|
| Ridge | 15.991 | 15.934 | 22.272 | 22.241 | 0.672 | 0.673 |
| Random Forest | 9.843 | 9.919 | 16.527 | 16.476 | 0.820 | 0.821 |
| **XGBoost (selected)** | 10.863 | **9.263** | 16.354 | **15.036** | 0.823 | **0.851** |

- The selected tuned XGBoost is the best on all three test metrics, which confirms the CV choice.
- Test errors are slightly lower than CV errors (9.26 vs 9.82): each CV model trained on only 2/3 of the train set,
  the final model on all of it. The test error is not worse than CV, so there is **no sign of overfitting**.
- All models are shown on the test set for completeness; the test results were **not** used to choose or re-tune anything.
- MAE 9.26 ≈ 8% of the average ADR.

![Regression: predicted vs actual ADR on the test set](../outputs/figures/regression_pred_vs_actual.png)

![Regression: residuals on the test set](../outputs/figures/regression_residuals.png)

![Regression: 15 most important features of the selected XGBoost](../outputs/figures/regression_feature_importance.png)

- The points follow the diagonal and the residuals are centred on 0.
- The largest errors are at the extremes: very cheap bookings (ADR below about 25) are over-predicted and the most
  expensive ones (above about 250) are under-predicted, because such prices are rare in the training data.
- The most important inputs are the **reserved room type**, then the meal plan, a few agents and the winter months
  (January, December): price depends mainly on the room and the season.

### 3.8 Inference

`src/inference/predict_regression.py` loads the saved pipeline (preprocessing + XGBoost) from
`artifacts/regression_xgboost.joblib` and predicts the ADR of a new booking without retraining
(Section 7 shows the commands).

### 3.9 Limitations

- 20 random settings per model may miss better configurations, especially for Random Forest.
- `DaysInWaitingList` depends on the interpretation of the prediction point (Section 2.3).
- 3-fold CV (instead of 5) was used to keep the random search fast; all regression models use the same folds,
  so the comparison is fair.
- Very cheap and very expensive bookings have the largest errors.

---
## 4. Task B – Classification (IsCanceled)

Code: `src/classification/`. Outputs: `outputs/tables/classification_*.csv`, figures in `outputs/figures/classification_*.png`.

### 4.1 Goal and prediction point

Predict `IsCanceled`: will a booking be canceled?

**Prediction point:** the moment the booking is **confirmed**. Only information the hotel has at that moment can be used.
The hotel can then plan overbooking, ask for a deposit, or contact guests who are likely to cancel.

### 4.2 Data

- 53,042 bookings after cleaning (same as all tasks).
- Train / test: 80 / 20, stratified on `IsCanceled`, seed 42 (`src/data/split.py`).

```
train: 42,433 bookings   (30.2% canceled)
test:  10,609 bookings   (30.2% canceled)
```

- The test set is used **once**, at the very end, only for the selected model.

### 4.3 Features and leakage audit

**21 features** = the 20 regression features + `ADR` (`CLASSIFICATION_FEATURES` in `src/features/selection.py`):

```
LeadTime, ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth,
StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, Meal,
MarketSegment, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled,
ReservedRoomType, DepositType, Agent, HasCompany, DaysInWaitingList, CustomerType, ADR
```

`ADR` is allowed here: the price is agreed when the booking is made.

**Removed columns** (after-booking columns, the outcome, the year, a duplicate channel column) and the
**DepositType check** ("Non Refund" is 97.2% canceled but is chosen at booking, so it is kept): see Section 2.

### 4.4 Preprocessing

Shared pipeline (`src/preprocessing/pipeline.py`), **inside** a scikit-learn `Pipeline` with the model:

- numbers: missing → median, then `StandardScaler`;
- categories: missing → "None", then one-hot (categories below 1% grouped together);
- 21 features → **58 columns**.

Because it is inside the Pipeline, in cross-validation the preprocessing is fitted on the training folds only
(no information from the validation fold leaks into it).

### 4.5 Models and evaluation protocol

Three models (`src/classification/models.py`):

| Model | Type |
|---|---|
| Logistic Regression | linear |
| Random Forest | ensemble (bagging of trees) |
| XGBoost | ensemble (gradient boosting) |

**Same protocol for all models:**
- 5-fold **stratified** cross-validation on the train set (the same 5 folds for every model, seed 42);
- the six required measures: accuracy, precision, recall, F1, ROC-AUC, PR-AUC;
- training time recorded.

**Why not accuracy:** only 30% of bookings are canceled. A model that always says "not canceled" already gets 70%
accuracy and finds no cancellation at all. So the main measure is **F1** (balance between precision and recall),
and ROC-AUC / PR-AUC are reported too.

```
precision = of the bookings we flag as "canceled", how many really are
recall    = of the bookings that really are canceled, how many we find
F1        = 2 × precision × recall / (precision + recall)
```

### 4.6 Baseline (untuned)

scikit-learn / XGBoost default settings (only the seed fixed). 5-fold CV on train
(`outputs/tables/classification_baseline_cv.csv`):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Time (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.733 | 0.664 | 0.234 | 0.346 | 0.743 | 0.571 | 3.5 |
| Random Forest | 0.742 | 0.597 | 0.444 | 0.509 | 0.770 | 0.607 | 7.7 |
| XGBoost | 0.746 | 0.633 | 0.382 | 0.477 | 0.780 | 0.627 | 5.5 |

The baselines look good on accuracy but **miss most cancellations** (recall 0.23–0.44).

### 4.7 Tuning

`GridSearchCV`, same 5 folds, best configuration chosen by **F1**.
`class_weight` / `scale_pos_weight` give more weight to the canceled class (30%):

| Model | Search space | Runs |
|---|---|---|
| Logistic Regression | `C`: 0.01, 0.1, 1, 10 · `class_weight`: None, balanced | 8 |
| Random Forest | `n_estimators`: 300 · `max_depth`: None, 20 · `min_samples_leaf`: 1, 3, 5 · `max_features`: sqrt, 0.5 · `class_weight`: None, balanced | 24 |
| XGBoost | `n_estimators`: 300, 600 · `max_depth`: 4, 6, 8 · `learning_rate`: 0.05, 0.1 · `subsample`: 0.8, 1.0 · `scale_pos_weight`: 1, 2.3 | 48 |

`scale_pos_weight` = 2.3 = not canceled / canceled (70 / 30).

**Best configurations** (`outputs/tables/classification_tuned_cv.csv`):

| Model | Best settings |
|---|---|
| Logistic Regression | C = 0.1, class_weight = balanced |
| Random Forest | 300 trees, max_depth = 20, max_features = sqrt, min_samples_leaf = 1, class_weight = balanced |
| XGBoost | 600 trees, max_depth = 6, learning_rate = 0.05, subsample = 1.0, scale_pos_weight = 2.3 |

### 4.8 Baseline vs tuned (5-fold CV on train)

| Model | Stage | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | baseline | 0.733 | 0.664 | 0.234 | 0.346 | 0.743 | 0.571 |
| Logistic Regression | tuned | 0.656 | 0.458 | 0.768 | 0.574 | 0.745 | 0.574 |
| Random Forest | baseline | 0.742 | 0.597 | 0.444 | 0.509 | 0.770 | 0.607 |
| Random Forest | **tuned** | 0.702 | 0.505 | **0.773** | **0.611** | **0.788** | **0.635** |
| XGBoost | baseline | 0.746 | 0.633 | 0.382 | 0.477 | 0.780 | 0.627 |
| XGBoost | tuned | 0.705 | 0.507 | 0.755 | 0.607 | 0.785 | 0.633 |

- Tuning raised **F1 for all three models** (+0.10 to +0.23) and recall from 0.23–0.44 to about 0.77.
- Accuracy went **down** (−0.04 to −0.08). This is expected: the balanced weights make the models flag more bookings as
  "canceled", so they find many more real cancellations but also make more false alarms. With 70/30 classes,
  F1 and recall matter more than accuracy.
- ROC-AUC barely changes: tuning moved the balance between precision and recall more than it improved ranking.

Tuning time: Logistic Regression 24 s, XGBoost 191 s, Random Forest 784 s.

### 4.9 PCA and LDA

(`src/classification/pca_lda.py`, `outputs/tables/classification_pca_lda_cv.csv`)

**PCA:** fitted on the preprocessed train set. **25 components** keep **95%** of the variance of the 58 columns
. The first component holds only 15% and the first three 32% — the information is
spread over many directions, so many components are needed.

**LDA:** uses the labels to find the direction that separates the two classes best.
With 2 classes LDA gives at most **1** component (number of classes − 1).

Both are steps **inside** the Pipeline, so in CV they are fitted on the training folds only (important for LDA,
because it uses the labels). All three tuned models were tested with each representation:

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

- The **original features are best for every model** (highest F1, ROC-AUC and PR-AUC).
- PCA throws away 5% of the variance and mixes the columns, which hurts the tree models most
  (they split on single, meaningful columns).
- LDA squeezes everything into 1 number, which is too little information for the tree models.
- So the deployed model uses the original features.

![Classification: cumulative explained variance of PCA](../outputs/figures/classification_pca_variance.png)

### 4.10 Model selection

**Rule:** the tuned model with the **highest mean 5-fold CV F1** on the train set (`src/classification/final_model.py`).

```
Random Forest   0.611   ← selected
XGBoost         0.607
Logistic Reg.   0.574
```

Random Forest is also the best on ROC-AUC (0.788) and PR-AUC (0.635). The test set played no part in this choice.

### 4.11 Final test (used once)

Random Forest, fitted on the whole train set with the tuned settings, evaluated on the 10,609 test bookings
(`outputs/tables/classification_test_results.csv`, `outputs/figures/classification_test_results.png`):

| Set | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| CV (train) | 0.702 | 0.505 | 0.773 | 0.611 | 0.788 | 0.635 |
| **Test** | **0.704** | **0.506** | **0.770** | **0.611** | **0.789** | **0.630** |

**Confusion matrix (test):**

|  | Predicted: not canceled | Predicted: canceled |
|---|---|---|
| **Actually not canceled** (7,405) | 4,997 | 2,408 (false alarm) |
| **Actually canceled** (3,204) | 737 (missed) | 2,467 |

![Classification: confusion matrix, ROC and precision-recall curves of the selected model on the test set](../outputs/figures/classification_test_results.png)

- Test and CV results are almost the same → the model does **not overfit**, and the CV estimate was reliable.
- The model finds **77% of the cancellations** (2,467 of 3,204) and misses 737.
- About half of the bookings it flags are real cancellations (precision 0.51); the rest are false alarms.
- For a hotel this trade-off is usually acceptable: a missed cancellation means an empty room (lost money),
  while a false alarm only means an extra reminder or a deposit request.

### 4.12 Inference

The whole pipeline (preprocessing + Random Forest) is saved to `artifacts/classification_model.joblib`
and loaded for new bookings, with no retraining:

```
python main.py predict --task classification --json docs/sample_booking.json
python main.py gui          # page "Predict a booking"
```

### 4.13 Limitations

- The decision threshold is the default 0.5. Moving it would trade recall against precision; it was not tuned.
- Precision is about 0.5: half of the "canceled" warnings are false alarms.
- "Non Refund" deposits are almost always canceled; the model relies on this pattern, which may be specific to this hotel.
- Random Forest tuning is the slowest step (about 13 minutes).

---
## 5. Task C – Clustering

Code: `src/clustering/`. Outputs: `outputs/tables/clustering_*.csv`, figures in `outputs/figures/clustering_*.png`, models in `artifacts/clustering/`.
All clustering numbers come from one run of `python main.py cluster` on Google Colab (High-RAM, 51 GB, 14 Dec 2026).

### 5.1 Goal

Find groups of bookings (customer segments) without using any label.
The hotel can use the groups for pricing and marketing, and a new booking can be put into a group.

### 5.2 Data used

- Rows: 53,042 bookings (after cleaning, same as Milestone 1).
- No train/test split. Clustering has no target, so all rows are used.
- **10 features:**

```
LeadTime, StaysInWeekendNights, StaysInWeekNights, Adults, Meal,
MarketSegment, ReservedRoomType, Agent, CustomerType, ADR
```

- Used **only after** clustering, to describe the groups (post-hoc), never to build them:

```
IsCanceled, TotalOfSpecialRequests, IsRepeatedGuest, DepositType,
ArrivalDateMonth, Children, HasCompany
```

### 5.3 How we chose the features: 15 → 12 → 10

All tests are in `outputs/tables/clustering_feature_test.csv`
(K-Means with k = 3, 4, 5 on each feature set; code: `src/clustering/evaluation.py`).

**How K-Means decides (needed to understand the steps below).**
K-Means puts bookings with a small distance in the same cluster.
The distance between two bookings adds up the (squared) difference in every column:

```
distance = √( (x1 − y1)² + (x2 − y2)² + ... )
```

So a column with **big jumps** between its values adds a big number to the distance,
and it can decide the clusters alone, even if the other columns say the bookings are similar.

#### Step 1 — Milestone 1 list: 15 features

Milestone 1 kept `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateDayOfMonth` with one condition:
*keep them only if the clusters are not split by date.*

#### Step 2 — Remove the 3 date columns → 12 features

| Features | Silhouette (k=4) | Year difference between clusters |
|---|---|---|
| 15 (with dates) | 0.116 | 0.77 |
| 12 (no dates) | 0.158 | 0.27 |

With the dates, the clusters were mostly "bookings from 2015" vs "2016/2017". That is not a customer type.

Why: the year has only 3 values with big gaps between them, so after scaling the year difference is always large.
Month also becomes 12 one-hot columns that add a lot of weight to the distance.
The year also never repeats (same reason it was removed from regression and classification).
So the condition from Milestone 1 failed, and the 3 date columns were removed.

#### Step 3 — The 12 features gave strange clusters

With 12 features, the best K-Means was k = 3 with Silhouette 0.32, but:

| Cluster | Share | Children (avg) | HasCompany |
|---|---|---|---|
| Families | 9.1% | 1.43 | 0% |
| Everything else | **85.7%** | 0.00 | 0% |
| Companies | 5.2% | 0.01 | 100% |

The clusters were decided by **two columns only**: `Children` and `HasCompany`.
The other 10 columns had almost no effect, and 85.7% of the bookings ended up in one cluster.

Why: both columns are **almost always 0**. After scaling, the jump from 0 to 1 is very large,
so these two columns took over the distance — the same problem as the year in Step 2.
K-Means is built for continuous numbers, not for columns that are almost always 0.
Also, `HasCompany` repeats `MarketSegment` (the most common segment in the company cluster was Corporate),
and Milestone 1 criterion 3 says: no redundant columns.

#### Step 4 — Test: with vs without `Children` and `HasCompany`

We ran both sets on our laptop (`compare_features_test.py`, K-Means, k = 2 … 10):

|  | With (12) | Without (10) |
|---|---|---|
| Best k | 3 | 5 |
| Silhouette | 0.317 | 0.164 |
| Davies–Bouldin | 1.211 | 1.747 |
| Calinski–Harabasz | 9,897 | 7,962 |
| Biggest cluster | 85.7% | 39.3% |
| Who decides the clusters | 2 columns | all columns |

Terminal output of `compare_features_test.py` (run on our laptop, 27 Nov 2026):

```
=== WITH Children/HasCompany: 12 features -> 37 columns -> 10 PCA ===
k= 2 | Sil=0.126 | DB=2.416 | CH=7,687 | sizes %: [51.5 48.5]
k= 3 | Sil=0.317 | DB=1.211 | CH=9,897 | sizes %: [85.7  9.1  5.2]
k= 4 | Sil=0.181 | DB=1.681 | CH=9,980 | sizes %: [50.5 35.7  8.7  5.2]
k= 5 | Sil=0.180 | DB=1.555 | CH=9,811 | sizes %: [44.8 21.6 20.1  8.4  5.2]
k= 6 | Sil=0.182 | DB=1.514 | CH=9,510 | sizes %: [35.7 23.3 14.8 13.   8.   5.2]
k= 7 | Sil=0.185 | DB=1.495 | CH=9,234 | sizes %: [29.9 19.9 13.  12.9 11.4  7.8  5.2]
k= 8 | Sil=0.182 | DB=1.459 | CH=9,115 | sizes %: [23.7 20.8 13.1 12.  10.8  7.6  6.9  5.1]
k= 9 | Sil=0.179 | DB=1.454 | CH=8,674 | sizes %: [22.7 14.  13.1 12.5  9.5  9.2  7.3  6.8  5.1]
k=10 | Sil=0.181 | DB=1.383 | CH=8,323 | sizes %: [18.8 15.6 14.1 12.7  9.   8.8  8.1  7.2  5.1  0.6]

Best k=3 (Silhouette=0.317) — what each cluster looks like:
         share_pct  lead_time    adr  week_nights  weekend_nights  adults  children  company_pct  cancel_pct
cluster
0              9.1       87.4  155.2          2.4             0.9     1.9       1.4          0.1        35.1
1             85.7       80.3  109.1          2.3             0.9     1.9       0.0          0.0        30.8
2              5.2       23.6   77.7          1.5             0.5     1.2       0.0        100.0        12.1

=== WITHOUT Children/HasCompany: 10 features -> 35 columns -> 10 PCA ===
k= 2 | Sil=0.142 | DB=2.292 | CH=9,046 | sizes %: [52.4 47.6]
k= 3 | Sil=0.143 | DB=1.997 | CH=8,553 | sizes %: [43.8 28.2 28.1]
k= 4 | Sil=0.153 | DB=1.927 | CH=8,125 | sizes %: [41.4 20.5 20.1 18. ]
k= 5 | Sil=0.164 | DB=1.747 | CH=7,962 | sizes %: [39.3 19.1 17.3 14.6  9.8]
k= 6 | Sil=0.152 | DB=1.707 | CH=7,662 | sizes %: [25.2 22.  17.2 16.2 12.   7.5]
k= 7 | Sil=0.153 | DB=1.698 | CH=7,138 | sizes %: [24.  20.3 16.2 13.2 11.7  7.5  7.2]
k= 8 | Sil=0.148 | DB=1.697 | CH=6,812 | sizes %: [20.8 16.1 14.4 12.7 11.  10.3  7.4  7.1]
k= 9 | Sil=0.149 | DB=1.622 | CH=6,544 | sizes %: [19.  15.9 15.  12.3 11.2  9.9  8.7  7.4  0.6]
k=10 | Sil=0.147 | DB=1.647 | CH=6,210 | sizes %: [16.8 15.6 14.7 12.1 10.2  9.7  8.7  7.4  4.1  0.6]

Best k=5 (Silhouette=0.164) — what each cluster looks like:
         share_pct  lead_time    adr  week_nights  weekend_nights  adults  children  company_pct  cancel_pct
cluster
0             17.3       34.6   92.8          1.6             0.6     1.0       0.1         22.9        19.5
1             19.1       66.2  168.3          2.2             0.8     2.4       0.4          0.3        35.4
2              9.8       96.2  108.9          5.1             2.2     2.0       0.1          1.1        39.4
3             14.6      223.3   99.4          2.4             0.8     1.9       0.1          1.4        41.2
4             39.3       44.5   97.6          1.9             0.7     2.0       0.1          2.1        26.1
```

The scores are higher **with** the two columns, but the clusters are not useful:
two small groups and one big "everything else".
**Without** them, the clusters are balanced and each one has a clear meaning (see 5.13).

#### Step 5 — What other people got on the same dataset

| Work | Method | Silhouette |
|---|---|---|
| GitHub project (vidushaathukorala) | K-Means, k=4 | 0.21 |
| same project | Agglomerative | 0.18 |
| same project | DBSCAN | 0.24 |
| GitHub project (pesandu-pk) | K-Means, k=3 | 0.26 |

Nobody found clean, well-separated clusters on this data.
A master's thesis on Portuguese city hotels found that **lead time** is the main difference between booking groups
(about 221, 88 and 15 days) — the same thing our 10-feature clusters show.
Dolnicar et al. (2018) explain that customer data rarely has natural, separated clusters.
In that case the segmentation is called **constructive**: it is judged by whether the segments are useful and
stable, not by the Silhouette alone.

#### Decision

**10 features.** `Children` and `HasCompany` are removed from building the clusters
and kept only to describe them after clustering (like the dates).

### 5.4 Preprocessing

1. Shared pipeline (`src/preprocessing/pipeline.py`): numbers are filled with the median and scaled (StandardScaler);
   categories are one-hot encoded. 10 features become **35 columns**.
2. **PCA** reduces 35 columns to **10 components**, keeping **91.1%** of the information (variance).

### 5.5 PCA and eigenvalues

PCA finds new axes (principal components). Each axis is a mix of all the original columns.
The **eigenvalue** of an axis is how much information (variance) it holds.

```
PC1 = 22.4%
PC2 = 18.0%
PC3 = 13.1%
...
PC1–PC10 = 91.1%
```

The eigenvalues are **not equal**: the first few axes hold most of the information, so PCA can compress the data.

**If all eigenvalues were equal:** the data would be like a ball, spread the same in every direction.
Every axis would hold the same small share (1/35 ≈ 2.9%), so we would need 32 of 35 axes to reach 90%.
PCA would not reduce anything. A 2D plot would keep only about 6% of the information:
points would still be spread out (not one point), but groups that differ in the dropped directions would look mixed together.
The data would collapse into one point only if an eigenvalue were **zero** (no variation at all in that direction).

**The 2D plot:** a plot can only have two axes (x = PC1, y = PC2), so it shows **40%** of the information.
It is used only to look at the groups. All three algorithms run on the 10 components.

![Clustering: explained variance of PCA (35 columns)](../outputs/figures/clustering_pca_variance.png)

The project asks for "a PCA-based or other justified two-dimensional visualization". We made two:

| Figure | Method | Bookings | What it shows |
|---|---|---|---|
| `clustering_pca_2d.png` | PCA | 5,000 random | the 2 directions with the most information; one dot per booking, colored by cluster, for all 3 algorithms |
| `clustering_lda_2d.png` | LDA projection | all 53,042 | the 2 directions that **separate the clusters** of the final model best |

- **PCA** does not know the clusters: it shows the data as it is. 53,042 dots on top of each other become one blob,
  so this plot uses a random sample.
- **LDA projection** uses the cluster numbers found by the final model, and finds the view where the clusters are most apart.
  It is fast, so it uses **all** bookings. LDA gives at most (number of clusters − 1) directions,
  so with only 2 clusters it draws one direction as a histogram.
- Because LDA uses the cluster numbers, the clusters always look more separated there than in PCA.
  It shows *how* the clusters differ, not proof that they are well separated (the 3 measures do that).

![Clustering: 2D PCA view (5,000 random bookings) of the three tuned algorithms](../outputs/figures/clustering_pca_2d.png)

![Clustering: LDA projection of the final K-Means clusters (all 53,042 bookings)](../outputs/figures/clustering_lda_2d.png)

### 5.6 Evaluation measures (internal evaluation measures)

They are called **internal** because there is no correct answer to compare with.
They grade the clusters using only the data itself.
All three check two things: points inside a cluster should be close, and clusters should be far apart.
Code: `src/clustering/metrics.py`.

#### Silhouette (higher is better, range −1 to 1)

Looks at **each point** separately.

```
a = average distance from the point to all other points in its own cluster
b = average distance from the point to all points in the nearest other cluster
s = (b − a) / max(a, b)
Silhouette = average of s over all points
```

- Near 1: the point is close to its own cluster and far from the others.
- Near 0: the point is on the border between two clusters.
- Negative: the point is probably in the wrong cluster. A negative **average** means the clustering is bad.

Computed on a random sample of 5,000 points, because it needs the distance between every two points.

Reading the value (Kaufman & Rousseeuw, 1990):

| Silhouette | Meaning |
|---|---|
| 0.71 – 1.00 | strong structure |
| 0.51 – 0.70 | reasonable structure |
| 0.26 – 0.50 | weak structure, could be artificial |
| ≤ 0.25 | no substantial structure |

#### Davies–Bouldin (lower is better, range 0 to ∞)

Looks at **each cluster as a whole** (its center and its scatter), and compares every pair of clusters.

```
cᵢ  = center (mean) of cluster i
Sᵢ  = scatter of cluster i = average distance ‖x − cᵢ‖ of its points to the center (no squaring)
Mᵢⱼ = distance between centers ‖cᵢ − cⱼ‖
Rᵢⱼ = (Sᵢ + Sⱼ) / Mᵢⱼ
Dᵢ  = max over j≠i of Rᵢⱼ       (the cluster it is most likely to be confused with)
DB  = (1/k) × Σ Dᵢ
```

- Small scatter → smaller value.
- Centers far apart → smaller value.
- Only comparable on the same data (no fixed scale like Silhouette).

#### Calinski–Harabasz (higher is better, range 0 to ∞)

Looks at **all clusters at once**.

```
n = number of points
k = number of clusters
c = overall center of all points
W = within-cluster dispersion  = Σ ‖x − cᵢ‖²             (squared)
B = between-cluster dispersion = Σ nᵢ × ‖cᵢ − c‖²

CH = [ B / (k − 1) ] / [ W / (n − k) ]
```

- Clusters far apart (big B) and tight (small W) → bigger value.
- Dividing by (k − 1) and (n − k) stops the value from growing just because k is larger.

#### Summary

| Measure | Looks at | Better | Range |
|---|---|---|---|
| Silhouette | each point | higher | −1 to 1 |
| Davies–Bouldin | each pair of clusters | lower | 0 to ∞ |
| Calinski–Harabasz | all clusters at once | higher | 0 to ∞ |

### 5.7 Untuned vs tuned

- **Untuned (baseline):** the default settings of scikit-learn, without trying anything.
  For example, `KMeans()` always uses k = 8 for any data.
- **Tuned:** try many settings, compute the Silhouette for each, and keep the best.

**Selection rule for tuning:** highest Silhouette, and the result must have at least 2 clusters with ≥ 2% of the bookings each,
and no cluster with more than 90%.
Reason: a segment must be big enough to be useful ("substantiality", Dolnicar et al., 2018).
Some settings get a very high Silhouette by putting 98–100% of the bookings in one cluster and a few outliers in the others
(for example Agglomerative with `complete` linkage and k = 2: Silhouette 0.78, one cluster = 100%). Those are not segments.
For DBSCAN, settings that leave more than 25% of the bookings as noise are also rejected.

Choosing **between** the three algorithms uses all 3 measures, not Silhouette alone (Section 5.12).

### 5.8 Algorithm 1 — K-Means

Code: `src/clustering/kmeans.py`.

**Steps**

```
1. Choose k (number of clusters).
2. Put k centers in random places (or with k-means++, which spreads them apart).
3. Each point computes its distance to every center and joins the nearest one.
4. Each center moves to the mean of its points.
5. Repeat 3–4 until no point changes cluster (the centers stop moving).
6. Repeat everything 10 times with different random starts (n_init=10) and keep the best.
```

Distance between a point and a center, with 10 features:

```
distance = √( (x1 − c1)² + (x2 − c2)² + ... + (x10 − c10)² )
```

**Tuning**

```
n_clusters: 2, 3, 4, 5, 6, 7, 8, 9, 10
init:       k-means++, random
→ 18 runs
```

k starts at 2: with k = 1 there is no other cluster, so Silhouette cannot be computed.

| k | Silhouette | Davies–Bouldin | Calinski–Harabasz |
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

(k-means++ shown; `random` gives almost the same values.)

k = 5 has the highest Silhouette. Davies–Bouldin is best at k = 9 and Calinski–Harabasz at k = 2,
so the three measures do not agree on one k — another sign the data has no strong natural clusters.

![K-Means: Silhouette and elbow (inertia) for each k](../outputs/figures/clustering_kmeans_k.png)

### 5.9 Algorithm 2 — Agglomerative (hierarchical)

Code: `src/clustering/agglomerative.py`.

**Steps**

```
1. Every point starts as its own cluster (n points → n clusters).
2. Compute the distance between every two clusters (using the linkage).
3. Merge the two closest clusters into one (number of clusters goes down by 1).
4. Go back to step 2.
5. Stop when the number of clusters = k.
```

Whole clusters are merged; a point never moves to another cluster after it is merged.
There is no randomness: the same data always gives the same result.

**Linkage** = how the distance between two clusters is measured:

| Linkage | Distance between two clusters |
|---|---|
| complete | the two farthest points |
| average | the average distance between all points of both clusters |
| ward | how much the scatter inside the clusters (W) increases if they are merged |

In every case the pair with the **smallest** value is merged.

The **dendrogram** draws all the merge steps as a tree. Choosing k is like cutting the tree where it has k branches.

It keeps the distance between every two points in memory:

```
5,000 bookings   →  12.5 million distances  →  about 0.1 GB
53,042 bookings  →  1.4 billion distances   →  about 11 GB
```

A laptop with 16 GB RAM cannot run the 21 tuning runs on all bookings, so we ran the whole clustering on
Google Colab with High-RAM (51 GB). Agglomerative now uses **all 53,042 bookings**.
The project asks for a dendrogram "where computationally practical". We made two:

| Figure | Method | Bookings |
|---|---|---|
| `clustering_dendrogram.png` | Ward on a sample | 5,000 random |
| `clustering_dendrogram_birch.png` | BIRCH + Ward | all 53,042 |

**BIRCH** (Zhang et al., 1996) is a hierarchical method made for big data:

```
1. Read all bookings once and put bookings that are very close (closer than threshold = 1.5)
   into the same small subcluster  →  53,042 bookings become 359 subclusters.
2. Run Ward on the 359 subcluster centers and draw the tree.
```

It needs very little memory (it never keeps the distance between every two bookings), and takes under a second.
Both dendrograms draw only the last 30 merges (truncated): a tree with thousands of branches cannot be read.

![Dendrogram: Ward on 5,000 random bookings](../outputs/figures/clustering_dendrogram.png)

![Dendrogram: BIRCH + Ward on all 53,042 bookings](../outputs/figures/clustering_dendrogram_birch.png)

**Tuning**

```
n_clusters: 2, 3, 4, 5, 6, 7, 8
linkage:    ward, complete, average
→ 21 runs
```

Result on all 53,042 bookings (`outputs/tables/clustering_agglomerative_tuning.csv`):

- The best setting that passed the selection rule is **k = 2, ward** — the same as the default (Silhouette 0.163).
  So tuning confirmed that the default was already the best valid setting.
- `complete` and `average` got much higher Silhouettes (up to 0.70) only by putting almost all bookings in one cluster
  and a few outliers in the others, so the selection rule rejected them. For k = 2 the second cluster was so small that it
  did not even appear in the 5,000-point Silhouette sample (Silhouette = empty).
- The k = 2 ward clusters are **81% / 19%**: the 19% are mostly solo travellers (1 adult, short lead time, lower price).
  Why k = 2 scores well: `Adults` is almost always 2, so the jump to 1 adult is large after scaling and separates
  solo travellers clearly. It is an easy split, not a richer segmentation.

### 5.10 Algorithm 3 — DBSCAN

Code: `src/clustering/dbscan.py`.

**Idea:** a cluster is a crowded area. Points that stand alone are noise.

**Two settings**

```
eps          = radius of the circle around each point
min_samples  = minimum number of points inside the circle (the point itself counts)
```

**Steps**

```
1. Every point draws a circle of radius eps and counts the points inside.
2. If count ≥ min_samples → the point is a core point.
3. Core points inside each other's circle → same cluster (chains of cores form one cluster).
4. A point that is not core, but is inside a core's circle → joins that cluster.
5. A point that is not core and not inside any core's circle → noise (label −1).
```

k is **not** given: the number of clusters comes out by itself.

**Small example** (points 1, 2, 4, 8, 9, 20, 22):

```
eps=2, min_samples=2  →  {1, 2, 4}, {8, 9}, {20, 22}           3 clusters, no noise
eps=2, min_samples=3  →  {1, 2, 4}, noise = 8, 9, 20, 22       1 cluster, 4 noise
```

One setting changed, and the whole result changed.

**Effect of eps**

```
eps too small  →  circles don't touch  →  many tiny clusters + lots of noise
eps too big    →  almost every circle touches  →  one huge cluster
```

Two groups stay separate only if the gap between them is bigger than eps.

**How the settings were chosen**

- **min_samples:** a common rule is 2 × number of dimensions (Schubert et al., 2017).
  We have 10 dimensions → about 20, so we tried 10, 20, 30, 50.
- **eps:** from the **k-distance plot**.
  For every booking, measure the distance to its 30th nearest neighbor, sort these distances, and plot them.
  The line stays low and then rises suddenly. The bend (elbow) is a good eps:
  before the bend = inside a crowd, after the bend = alone (noise).
  The bend is around 1.4 – 2.0 (figure below), so we tried:

```
eps:         0.8, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2
min_samples: 10, 20, 30, 50
→ 36 runs
```

Silhouette is computed without the noise points.
All 36 results: `clustering_dbscan_tuning.csv`.

![DBSCAN: k-distance plot (red line = chosen eps)](../outputs/figures/clustering_dbscan_k_distance.png)

**Sample or all rows?**
At first DBSCAN ran on a random sample of 10,000 bookings. We tested the same settings on all 53,042 bookings
(12-feature version, `min_samples = 30`):

| eps | Time | Clusters | Noise | Biggest cluster | Silhouette |
|---|---|---|---|---|---|
| 1.2 | 16.7 s | 9 | 5.1% | 64.8% | 0.191 |
| 1.6 | 30.8 s | 9 | 1.9% | 63.3% | 0.190 |
| 2.0 | 45.6 s | 4 | 0.7% | 86.0% | 0.198 |
| 2.2 | 56.9 s | 3 | 0.4% | 94.9% | 0.405 |

![Terminal output of dbscan_full_test.py](images/dbscan_full_test.png)

*Terminal output of `dbscan_full_test.py` (run on our laptop, 27 Nov 2026).*

- The same eps gave a different result on more points (eps = 1.2: 6 clusters and 16% noise on 10,000,
  but 9 clusters and 5% noise on 53,042). With more points, every circle has more neighbors,
  so `min_samples` is reached more easily. So eps and min_samples depend on the data size, and settings
  tuned on a sample do not carry over to all rows.
- eps = 2.2 has a high Silhouette (0.405), but one cluster holds 94.9% of the bookings: the circles are so big that almost everything connects.
- Each run takes under a minute on our laptop, so **DBSCAN now runs on all 53,042 bookings** (full tuning ≈ 20 minutes).

### 5.11 Comparison of the three algorithms

|  | K-Means | Agglomerative | DBSCAN |
|---|---|---|---|
| You give k? | yes | yes | no |
| Randomness? | yes (start) | no | no |
| Noise points? | no | no | yes |
| Looks for | nearest center | nearest two clusters | crowded areas |
| Data used | all 53,042 | all 53,042 (Colab) | all 53,042 |

### 5.12 Results — untuned vs tuned

(`outputs/tables/clustering_baseline_vs_tuned.csv`)

| Algorithm | Stage | Settings | Clusters | Noise | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ |
|---|---|---|---|---|---|---|---|
| K-Means | untuned | k=8 | 8 | 0% | 0.148 | 1.697 | 6,812 |
| K-Means | **tuned** | **k=5** | 5 | 0% | **0.164** | 1.747 | 7,962 |
| Agglomerative | untuned | k=2, ward | 2 | 0% | 0.163 | 1.876 | 7,503 |
| Agglomerative | tuned | k=2, ward (same) | 2 | 0% | 0.163 | 1.876 | 7,503 |
| DBSCAN | untuned | eps=0.5, min=5 | 946 | 20.5% | 0.050 | 1.224 | 281 |
| DBSCAN | tuned | **eps=1.4, min=20** | 4 | 1.9% | 0.160 | 1.801 | 4,542 |

- **K-Means:** tuning improved Silhouette and Calinski–Harabasz. Davies–Bouldin got slightly worse (more clusters at k=8 are tighter).
- **Agglomerative:** tuning confirmed the default (k = 2, ward) is already the best valid setting.
- **DBSCAN:** the default eps = 0.5 is far too small: the circles barely touch, so it made 946 tiny clusters and left
  20.5% of the bookings as noise. Tuned (eps = 1.4, min_samples = 20): 4 clusters of 71%, 19%, 8% and 0.3%, and only 1.9% noise.
  Settings with eps ≥ 1.8 were rejected: the circles are so big that almost everything connects into one cluster
  (for example eps = 2.0 gave Silhouette 0.75, but with one cluster holding almost all bookings).

**How the final model is chosen** (`pick_final_model` in `src/clustering/metrics.py`):

1. Take the tuned result of each of the 3 algorithms (all three ran on all 53,042 bookings).
2. The model that is best in **at least 2 of the 3 measures** wins.
3. If each model wins one measure (a tie): standardize each measure across the 3 models,
   flip Davies–Bouldin (lower is better), take the average, and the highest average wins.

Why not Silhouette alone: the measures can disagree. In the earlier 5,000-sample test, Agglomerative k = 2 had a slightly
higher Silhouette than K-Means k = 5 (0.169 vs 0.164), but K-Means was better on Davies–Bouldin. Using the majority of
three measures that look from different sides (each point, each pair of clusters, all clusters) is more reliable than one number.

**Result:**

| Tuned model | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ |
|---|---|---|---|
| **K-Means (k=5)** | **0.164** | **1.747** | **7,962** |
| Agglomerative (k=2) | 0.163 | 1.876 | 7,503 |
| DBSCAN (eps=1.4) | 0.160 | 1.801 | 4,542 |

**Selected model: K-Means, k = 5.** It is the best in all 3 measures, so no tie-break was needed.
The three Silhouettes are very close (0.160–0.164), which is another sign that the data has no strong natural clusters;
K-Means also gives the most useful segmentation (5 balanced groups, Section 5.13).

### 5.13 The groups (K-Means, k = 5)


(`outputs/tables/clustering_cluster_profiles.csv`)

| Group | Share | Lead time | Price (ADR) | Adults | Nights | Children* | Company* | Cancel rate* | Peak month* |
|---|---|---|---|---|---|---|---|---|---|
| Typical bookings | 39.4% | 44 days | 98 | 2.0 | 2.7 | 0.06 | 2% | 26% | March |
| Higher price | 19.1% | 66 days | 168 | 2.4 | 3.0 | 0.38 | 0% | 35% | August |
| Solo travellers | 17.3% | 35 days | 93 | 1.0 | 2.2 | 0.07 | 23% | 19% | May |
| Early planners | 14.6% | 223 days | 99 | 1.9 | 3.2 | 0.09 | 1% | 41% | July |
| Long stays | 9.6% | 97 days | 109 | 2.0 | 7.3 | 0.13 | 1% | 40% | August |

\* Post-hoc only: not used to build the clusters.

Group names: we named each group by the feature where it differs most from the average booking.

What the hotel can do:

- **Early planners:** book 7 months ahead and cancel most (41%) → deposit or stricter cancellation rules, overbooking planning.
- **Higher price:** more guests and the most children → family rooms and offers in summer.
- **Solo travellers:** 1 adult, book late, cancel least, 23% are company bookings → business offers.
- **Long stays:** 7+ nights → discounts for longer stays.
- **Typical bookings:** standard marketing.

### 5.14 Limitations

- Silhouette 0.164 is in the "no substantial structure" range (Kaufman & Rousseeuw, 1990).
  Hotel bookings do not form strongly separated types; this is a **constructive** segmentation (Dolnicar et al., 2018),
  judged by how useful and balanced the groups are. Other projects on this dataset also got 0.18–0.26.
- The 12-feature version had higher scores (0.32), but only because two almost-always-0 columns decided the clusters (Section 5.3).
- The three measures do not agree on one best k.
- **Outliers were kept.** Cleaning (Milestone 1) removed only impossible bookings (no guests, no nights, ADR > 1000),
  as Dolnicar et al. (2018, Section 6.2) suggest for implausible values. Long stays (up to 34 nights) and very early
  bookings (up to 629 days) are real bookings, and they form real groups (Long stays 10%, Early planners 15%).
  Only about 160 bookings (0.3%) are more than 6 standard deviations above the mean in any feature.
- **Scaling.** Dolnicar et al. (2018, Section 6.4.2) suggest robust scaling (median and IQR) when outliers exist.
  We tested it with K-Means: similar quality (best Silhouette 0.186 vs 0.164), but the Silhouette kept rising up to
  k = 10, so there was no clear best k. StandardScaler gave a clear peak at k = 5 and is the same scaling used by
  the shared pipeline, so it was kept.
- Agglomerative needs about 11 GB of memory on all bookings, so the clustering is run on Google Colab (High-RAM).
- The 2D plot shows only 40% of the information, so some overlap in the plot may not exist in 10D.

### 5.15 Leakage audit

- No outcome or after-booking column is used to build the clusters; they appear only in the post-hoc profiles
  (Section 2.4).
- The hyperparameters are chosen with internal measures only; `IsCanceled` is never used to choose them.
- Checked by `python -m src.features.selection` (no leakage column and no target in any feature list).

### 5.16 How to run

```
python main.py cluster            # run everything (on Google Colab High-RAM, about 1 hour)
python main.py cluster --inspect  # show saved results without training (works on the laptop)
```

---
## 6. Final model comparison and selection

### 6.1 One protocol per task

| | Regression | Classification | Clustering |
|---|---|---|---|
| Data | 41,861 train / 10,459 test (paid bookings) | 42,433 train / 10,609 test | all 53,042 bookings |
| Preprocessing | shared pipeline (median, scaler, one-hot) | same | same + PCA to 10 components |
| Feature representation | 20 features → 58 columns | 21 features → 58 columns | 10 features → 35 columns → 10 PCA |
| Validation | 3-fold KFold on train | 5-fold stratified on train | internal measures on all rows |
| Tuning | RandomizedSearchCV, 20 settings, MAE | GridSearchCV, full grid, F1 | grid over k / linkage / eps, Silhouette with size rules |
| Selection rule | lowest tuned CV MAE | highest tuned CV F1 | best in ≥ 2 of 3 measures |
| Test | once, after selection | once, after selection | – |

### 6.2 All models, baseline vs tuned

**Regression** (CV = 3-fold on train; test = 10,459 bookings):

| Model | Stage | CV MAE | CV RMSE | CV R² | Test MAE | Test R² | Fit time (s) |
|---|---|---|---|---|---|---|---|
| Ridge | baseline | 15.955 | 22.474 | 0.679 | 15.991 | 0.672 | 0.14 |
| Ridge | tuned | 15.873 | 22.395 | 0.681 | 15.934 | 0.673 | 0.14 |
| Random Forest | baseline | 10.787 | 17.887 | 0.797 | 9.843 | 0.820 | 1.18 |
| Random Forest | tuned | 10.831 | 17.797 | 0.799 | 9.919 | 0.821 | 1.53 |
| XGBoost | baseline | 11.220 | 17.182 | 0.812 | 10.863 | 0.823 | 0.54 |
| **XGBoost** | **tuned → deployed** | **9.815** | **16.171** | **0.834** | **9.263** | **0.851** | 1.61 |

**Classification** (CV = 5-fold stratified on train; time = baseline CV time / tuning search time):

| Model | Stage | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC | CV PR-AUC | Time (s) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | baseline | 0.733 | 0.664 | 0.234 | 0.346 | 0.743 | 0.571 | 3.5 |
| Logistic Regression | tuned | 0.656 | 0.458 | 0.768 | 0.574 | 0.745 | 0.574 | 24 |
| Random Forest | baseline | 0.742 | 0.597 | 0.444 | 0.509 | 0.770 | 0.607 | 7.7 |
| **Random Forest** | **tuned → deployed** | 0.702 | 0.505 | **0.773** | **0.611** | **0.788** | **0.635** | 784 |
| XGBoost | baseline | 0.746 | 0.633 | 0.382 | 0.477 | 0.780 | 0.627 | 5.5 |
| XGBoost | tuned | 0.705 | 0.507 | 0.755 | 0.607 | 0.785 | 0.633 | 191 |

Selected model on the test set: accuracy 0.704, precision 0.506, recall 0.770, F1 0.611, ROC-AUC 0.789, PR-AUC 0.630.

**Clustering** (all 53,042 bookings):

| Algorithm | Stage | Settings | Clusters | Noise | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ |
|---|---|---|---|---|---|---|---|
| K-Means | baseline | k = 8 | 8 | 0% | 0.148 | 1.697 | 6,812 |
| **K-Means** | **tuned → selected** | k = 5 | 5 | 0% | **0.164** | **1.747** | **7,962** |
| Agglomerative | baseline | k = 2, ward | 2 | 0% | 0.163 | 1.876 | 7,503 |
| Agglomerative | tuned | k = 2, ward | 2 | 0% | 0.163 | 1.876 | 7,503 |
| DBSCAN | baseline | eps 0.5, min 5 | 946 | 20.5% | 0.050 | 1.224 | 281 |
| DBSCAN | tuned | eps 1.4, min 20 | 4 | 1.9% | 0.160 | 1.801 | 4,542 |

(Davies–Bouldin and Calinski–Harabasz are compared between the **tuned** models; the K-Means baseline with k = 8 has a
lower Davies–Bouldin, but the selection compares the tuned models only.)

### 6.3 PCA and LDA summary

| Task | Model(s) | Original | PCA | LDA | Decision |
|---|---|---|---|---|---|
| Regression | Ridge, RF, XGBoost (CV MAE) | 15.96 / 10.79 / 11.22 | 21.40 / 13.17 / 14.26 (24 comp., 95%) | not applicable (no classes) | original |
| Classification | LR, RF, XGBoost (CV F1) | 0.574 / 0.611 / 0.607 | 0.561 / 0.579 / 0.588 (25 comp., 95%) | 0.566 / 0.534 / 0.562 (1 comp.) | original |
| Clustering | all 3 algorithms | – | 10 components (91.1%) used for clustering | LDA used only to visualize the final clusters | PCA |

PCA and LDA are steps inside the `Pipeline`, so they are fitted on the training folds only.
In the supervised tasks they removed information the models needed. In clustering PCA is useful: it reduces 35
columns to 10, removes noise directions and speeds up the distance computations.

### 6.4 Why these models

- **Regression – XGBoost:** lowest CV MAE (9.82, about 9% lower than the best Random Forest, 10.79), and the test confirms it
  (MAE 9.26, R² 0.851).
- **Classification – Random Forest:** highest CV F1 (0.611); XGBoost is very close (0.607) but slightly lower on all of
  F1, recall, ROC-AUC and PR-AUC. F1 is the rule because only 30% of bookings are canceled (accuracy would reward a
  model that never predicts "canceled").
- **Clustering – K-Means k = 5:** best in all three measures among the tuned models, and it gives five balanced,
  interpretable segments.

---

## 7. End-to-end application (CLI and GUI)

The application only **loads** saved artifacts (`artifacts/*.joblib`); it never retrains when it starts.
The saved files contain the whole fitted pipeline (imputation, scaling, encoding and model), so a new booking goes
through exactly the same steps as the training data.

### 7.1 CLI (`main.py`)

```
python main.py analyze                                   # data quality tables + EDA figures
python main.py train --task regression                   # baseline, tuning, final fit, test, PCA
python main.py train --task classification               # baseline, tuning, PCA/LDA, final model + test
python main.py train --task clustering                   # all 3 algorithms (same as: python main.py cluster)
python main.py cluster --inspect                         # show saved clustering results, no training
python main.py predict --task regression                 # ADR of the sample booking
python main.py predict --task classification             # cancellation of the sample booking
python main.py predict --task classification --json docs/sample_booking.json
python main.py gui                                       # open the GUI
```

### 7.2 GUI (Streamlit, `app.py`)

| Page | What it does | Requirement covered |
|---|---|---|
| Predict a booking (real time) | enter one booking; ADR, cancellation probability and customer group update at once; "load a random test booking" shows the real values next to the predictions | regression and classification predictions, selected models, real-time prediction |
| Dataset & EDA | size before/after cleaning, the 7 quality tables, the EDA figure of any column, first rows | basic dataset information and analysis results |
| Regression | selected model and best hyperparameters, baseline, tuning, PCA and test tables, 4 figures | model comparison, tuning results, evaluation |
| Classification | selected model, best hyperparameters and test scores, baseline, tuned, PCA/LDA and test tables, confusion matrix / ROC / PR figure | model comparison, tuning results, evaluation |
| Clustering | selected model, baseline vs tuned, tuning tables, group profiles, all 7 figures | view the clustering analysis |
| Train / load models | shows which saved models are loaded; buttons to (re)train each task | train models or load saved artifacts |

---

## 8. Reproduction commands

From the repository root, with Python 3.11 and the virtual environment active:

```
python -m pip install -r requirements.txt

python main.py analyze                       # outputs/tables/*.csv, outputs/figures/<column>_*.png
python -m src.features.selection             # checks the feature lists (no leakage column, no target)
python -m src.preprocessing.pipeline         # checks the preprocessing (no missing values after it)

python main.py train --task regression       # ~5 min
python main.py train --task classification   # ~20 min (Random Forest grid is the slowest)
python main.py train --task clustering       # ~1 h, needs ~25 GB RAM (we used Google Colab High-RAM)
python -m pytest                             # 10 automatic checks (data, leakage lists, preprocessing, inference)

python main.py gui
```

- Seed 42 everywhere; the same commands give the same tables.
- Trained models (`artifacts/`) are **not** in the submitted ZIP. The commands above regenerate them. To create only
  the two deployed supervised models from the saved best settings (about 1 minute):
  `python -m src.regression.final_fit` and `python -m src.classification.final_model`.

---

## 9. Team contributions

Taken from the GitHub commit history (`git shortlog`, `git log`). Work done in pairs on one laptop was pushed from one account; the partner is named in the same row.

| Member | Main contributions in the repository |
|---|---|
| Ahmed Khaled Elraiany (A7MAD273) | repository setup and README; data loading (`load_data.py`), cleaning (`clean.py`), train/test split (`split.py`), feature selection (`selection.py`), shared preprocessing pipeline; clustering DBSCAN, feature test, plots and pipeline; classification inference (`predict_classification.py`); `main.py` CLI; Streamlit GUI (`app.py`); report integration |
| Tervina Samir (Tervinasamir65) | EDA plots for every column (`eda_plots.py`) and figures; clustering preprocessing, metrics, K-Means and Agglomerative; clustering feature list |
| Mahmoud Adel (Mahmoud-Adel793) | data quality checks (`quality.py`) and `data_quality_notes.md`; the regression task (with Juliana Hany): dataset, baseline, tuning, final fit, test evaluation, PCA experiment, inference script, regression report |
| Mohamed Ashraf (m7md19006-eng) and Omar Kashef (omarkashef2005-prog) | the full classification task, done together (pair work, pushed from Mohamed Ashraf's account): baseline models, GridSearchCV tuning, PCA and LDA comparison, final model and test evaluation |
| Juliana Hany (julianasaad77-cyber) | the regression task together with Mahmoud Adel |

---

## 10. References

- António, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD 2016*.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
- Kuhn, M., & Johnson, K. (2013). *Applied Predictive Modeling*. Springer (near-zero variance rule, caret `nearZeroVar`).
- Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis.
  *Journal of Computational and Applied Mathematics*, 20, 53–65.
- Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data*. Wiley.
- Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE TPAMI*, 1(2), 224–227.
- Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics*, 3(1), 1–27.
- Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *JASA*, 58(301), 236–244.
- Zhang, T., Ramakrishnan, R., & Livny, M. (1996). BIRCH: an efficient data clustering method for very large databases. *SIGMOD 1996*.
- Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *KDD 1996*.
- Schubert, E., Sander, J., Ester, M., Kriegel, H.-P., & Xu, X. (2017). DBSCAN revisited, revisited. *ACM TODS*, 42(3).
- Dolnicar, S., Grün, B., & Leisch, F. (2018). *Market Segmentation Analysis*. Springer.
- Mendes, L. S. (ISCTE). Master's thesis on segmentation of Portuguese hotels.
  https://repositorio.iscte-iul.pt/bitstream/10071/22208/4/master_luma_salman_mendes.pdf
- vidushaathukorala, Hotel-booking-ml-analysis (GitHub). https://github.com/vidushaathukorala/Hotel-booking-ml-analysis
- pesandu-pk, hotel-booking-ml-analysis (GitHub). https://github.com/pesandu-pk/hotel-booking-ml-analysis
