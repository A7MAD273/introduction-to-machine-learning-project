# Milestone 2 Report (draft)

CSE382 — City Hotel (H2.csv)

> Draft in Markdown. It will be converted to PDF at the end.
> Section 1 (Regression) is in `docs/regression_report.md` and will be merged here at the end.
> All clustering numbers come from one run of `python main.py cluster` on Google Colab (High-RAM, 51 GB, 14 Dec 2026).

---

## 2. Classification

### 2.1 Goal and prediction point

Predict `IsCanceled`: will a booking be canceled?

**Prediction point:** the moment the booking is **confirmed**. Only information the hotel has at that moment can be used.
The hotel can then plan overbooking, ask for a deposit, or contact guests who are likely to cancel.

### 2.2 Data

- 53,042 bookings after cleaning (same as all tasks).
- Train / test: 80 / 20, stratified on `IsCanceled`, seed 42 (`src/data/split.py`).

```
train: 42,433 bookings   (30.2% canceled)
test:  10,609 bookings   (30.2% canceled)
```

- The test set is used **once**, at the very end, only for the selected model.

### 2.3 Features and leakage audit

**21 features** = the 20 regression features + `ADR` (`CLASSIFICATION_FEATURES` in `src/features/selection.py`):

```
LeadTime, ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth,
StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, Meal,
MarketSegment, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled,
ReservedRoomType, DepositType, Agent, HasCompany, DaysInWaitingList, CustomerType, ADR
```

`ADR` is allowed here: the price is agreed when the booking is made.

**Removed: they are known only after the prediction point (leakage)**

| Column | Why |
|---|---|
| `ReservationStatus` | it **is** the answer (Canceled / Check-Out / No-Show) |
| `ReservationStatusDate` | set when the booking ends (canceled or checked out) |
| `AssignedRoomType` | decided at arrival; a canceled booking never gets a room |
| `BookingChanges` | grows after the booking is made |
| `RequiredCarParkingSpaces` | asked at arrival; guests who cancel never ask |
| `TotalOfSpecialRequests` | grows after the booking is made |
| `Country` | may be filled or corrected at check-in |

**Removed: not useful**

| Column | Why |
|---|---|
| `ArrivalDateYear` | does not repeat, the model cannot use it for future years |
| `DistributionChannel` | a copy of `MarketSegment` |
| `Company` | 95% empty → replaced by `HasCompany` (0/1) |

**Indirect risk we checked: `DepositType`**

```
No Deposit   52,183 bookings   29.1% canceled
Non Refund      844 bookings   97.2% canceled
Refundable       15 bookings   66.7% canceled
```

"Non Refund" bookings are almost always canceled. This looks suspicious, but the deposit type is chosen
**when the booking is made**, so it is known at the prediction point and it is kept. It is a pattern in this hotel's
data, not information from the future.

### 2.4 Preprocessing

Shared pipeline (`src/preprocessing/pipeline.py`), **inside** a scikit-learn `Pipeline` with the model:

- numbers: missing → median, then `StandardScaler`;
- categories: missing → "None", then one-hot (categories below 1% grouped together);
- 21 features → **58 columns**.

Because it is inside the Pipeline, in cross-validation the preprocessing is fitted on the training folds only
(no information from the validation fold leaks into it).

### 2.5 Models and evaluation protocol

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

### 2.6 Baseline (untuned)

scikit-learn / XGBoost default settings (only the seed fixed). 5-fold CV on train
(`outputs/tables/classification_baseline_cv.csv`):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Time (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.733 | 0.664 | 0.234 | 0.346 | 0.743 | 0.571 | 3.5 |
| Random Forest | 0.742 | 0.597 | 0.444 | 0.509 | 0.770 | 0.607 | 7.7 |
| XGBoost | 0.746 | 0.633 | 0.382 | 0.477 | 0.780 | 0.627 | 5.5 |

The baselines look good on accuracy but **miss most cancellations** (recall 0.23–0.44).

### 2.7 Tuning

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

### 2.8 Baseline vs tuned (5-fold CV on train)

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

### 2.9 PCA and LDA

(`src/classification/pca_lda.py`, `outputs/tables/classification_pca_lda_cv.csv`)

**PCA:** fitted on the preprocessed train set. **25 components** keep **95%** of the variance of the 58 columns
(`classification_pca_variance.png`). The first component holds only 15% and the first three 32% — the information is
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

### 2.10 Model selection

**Rule:** the tuned model with the **highest mean 5-fold CV F1** on the train set (`src/classification/final_model.py`).

```
Random Forest   0.611   ← selected
XGBoost         0.607
Logistic Reg.   0.574
```

Random Forest is also the best on ROC-AUC (0.788) and PR-AUC (0.635). The test set played no part in this choice.

### 2.11 Final test (used once)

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

- Test and CV results are almost the same → the model does **not overfit**, and the CV estimate was reliable.
- The model finds **77% of the cancellations** (2,467 of 3,204) and misses 737.
- About half of the bookings it flags are real cancellations (precision 0.51); the rest are false alarms.
- For a hotel this trade-off is usually acceptable: a missed cancellation means an empty room (lost money),
  while a false alarm only means an extra reminder or a deposit request.

### 2.12 Inference

The whole pipeline (preprocessing + Random Forest) is saved to `artifacts/classification_model.joblib`
and loaded for new bookings, with no retraining:

```
python main.py predict --task classification --json docs/sample_booking.json
python main.py gui          # page "Predict a booking"
```

### 2.13 Limitations

- The decision threshold is the default 0.5. Moving it would trade recall against precision; it was not tuned.
- Precision is about 0.5: half of the "canceled" warnings are false alarms.
- "Non Refund" deposits are almost always canceled; the model relies on this pattern, which may be specific to this hotel.
- Random Forest tuning is the slowest step (about 13 minutes).

---

## 3. Clustering

### 3.1 Goal

Find groups of bookings (customer segments) without using any label.
The hotel can use the groups for pricing and marketing, and a new booking can be put into a group.

### 3.2 Data used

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

### 3.3 How we chose the features: 15 → 12 → 10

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
**Without** them, the clusters are balanced and each one has a clear meaning (see 3.13).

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

### 3.4 Preprocessing

1. Shared pipeline (`src/preprocessing/pipeline.py`): numbers are filled with the median and scaled (StandardScaler);
   categories are one-hot encoded. 10 features become **35 columns**.
2. **PCA** reduces 35 columns to **10 components**, keeping **91.1%** of the information (variance).

### 3.5 PCA and eigenvalues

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

Figures: `clustering_pca_variance.png`, `clustering_pca_2d.png`, `clustering_lda_2d.png`.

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

### 3.6 Evaluation measures (internal evaluation measures)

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

### 3.7 Untuned vs tuned

- **Untuned (baseline):** the default settings of scikit-learn, without trying anything.
  For example, `KMeans()` always uses k = 8 for any data.
- **Tuned:** try many settings, compute the Silhouette for each, and keep the best.

**Selection rule for tuning:** highest Silhouette, and the result must have at least 2 clusters with ≥ 2% of the bookings each,
and no cluster with more than 90%.
Reason: a segment must be big enough to be useful ("substantiality", Dolnicar et al., 2018).
Some settings get a very high Silhouette by putting 98–100% of the bookings in one cluster and a few outliers in the others
(for example Agglomerative with `complete` linkage and k = 2: Silhouette 0.78, one cluster = 100%). Those are not segments.
For DBSCAN, settings that leave more than 25% of the bookings as noise are also rejected.

Choosing **between** the three algorithms uses all 3 measures, not Silhouette alone (Section 3.12).

### 3.8 Algorithm 1 — K-Means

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

Figure: `clustering_kmeans_k.png` (Silhouette and elbow for each k).

### 3.9 Algorithm 2 — Agglomerative (hierarchical)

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

### 3.10 Algorithm 3 — DBSCAN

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
Figure: `clustering_dbscan_k_distance.png` (red line = chosen eps). All 36 results: `clustering_dbscan_tuning.csv`.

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

### 3.11 Comparison of the three algorithms

|  | K-Means | Agglomerative | DBSCAN |
|---|---|---|---|
| You give k? | yes | yes | no |
| Randomness? | yes (start) | no | no |
| Noise points? | no | no | yes |
| Looks for | nearest center | nearest two clusters | crowded areas |
| Data used | all 53,042 | all 53,042 (Colab) | all 53,042 |

### 3.12 Results — untuned vs tuned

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
K-Means also gives the most useful segmentation (5 balanced groups, Section 3.13).

### 3.13 The groups (K-Means, k = 5)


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

### 3.14 Limitations

- Silhouette 0.164 is in the "no substantial structure" range (Kaufman & Rousseeuw, 1990).
  Hotel bookings do not form strongly separated types; this is a **constructive** segmentation (Dolnicar et al., 2018),
  judged by how useful and balanced the groups are. Other projects on this dataset also got 0.18–0.26.
- The 12-feature version had higher scores (0.32), but only because two almost-always-0 columns decided the clusters (Section 3.3).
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

### 3.15 Leakage audit

- No outcome or after-booking columns are used to build the clusters
  (`IsCanceled`, `ReservationStatus`, `AssignedRoomType`, `BookingChanges`, special requests, etc.).
- These columns appear only in the post-hoc profiles.
- Checked by `python -m src.features.selection` (no leakage column and no target in any feature list).

### 3.16 How to run

```
python main.py cluster            # run everything (on Google Colab High-RAM, about 1 hour)
python main.py cluster --inspect  # show saved results without training (works on the laptop)
```

---

## References

- Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis.
- Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data*.
- Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure.
- Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis.
- Ward, J. H. (1963). Hierarchical grouping to optimize an objective function.
- Zhang, T., Ramakrishnan, R., & Livny, M. (1996). BIRCH: an efficient data clustering method for very large databases.
- Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters (DBSCAN).
- Schubert, E., Sander, J., Ester, M., Kriegel, H.-P., & Xu, X. (2017). DBSCAN revisited, revisited.
- Dolnicar, S., Grün, B., & Leisch, F. (2018). *Market Segmentation Analysis*. Springer.
- Mendes, L. S. (ISCTE). Master's thesis on segmentation of Portuguese hotels.
  https://repositorio.iscte-iul.pt/bitstream/10071/22208/4/master_luma_salman_mendes.pdf
- vidushaathukorala, Hotel-booking-ml-analysis (GitHub). https://github.com/vidushaathukorala/Hotel-booking-ml-analysis
- pesandu-pk, hotel-booking-ml-analysis (GitHub). https://github.com/pesandu-pk/hotel-booking-ml-analysis
