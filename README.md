# Hotel Booking Cancellation Prediction

Predicting which hotel bookings will be canceled, so revenue teams can plan overbooking, staffing and guest follow-ups with more confidence.

**Public Kaggle notebook (EDA, final model, evaluation, business conclusions):** [hotel-cancellation-v1](https://www.kaggle.com/code/subhanjandutta56/hotel-cancellation-v1)

## Results at a glance

- **Final model:** XGBoost (200 trees, depth 15, learning rate 0.15), chosen by cross-validated F1 and scored once on a held-out 20% test set of 23,878 bookings.
- **Test performance on the canceled class:** F1 **0.817**, recall **0.784**, precision **0.853**; overall accuracy 87%.
- **Tuning helped XGBoost, not RandomForest:** XGBoost went from F1 0.778 to 0.817, while RandomForest stayed at about 0.815 because its defaults were already near its ceiling.
- **Biggest single signal:** non-refundable bookings are canceled 99% of the time, yet a rule built only on that fact reaches F1 0.49. The model reaches 0.82 by also catching cancellations that deposit type cannot identify.

## Business Problem

Hotels lose revenue and struggle with staffing and inventory planning when bookings are canceled unpredictably. This project predicts **which upcoming bookings are likely to be canceled**, so revenue management can adjust overbooking policy and staffing decisions beforehand.

A model that reliably flags high-risk bookings lets the hotel decide whether to request a deposit or follow up with a guest before the cancellation happens.

## Data

- **Dataset:** [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle).
- **Size and scope:** 119,390 bookings from two Portuguese hotels, a city hotel and a resort, 2015-2017.
- **Origin:** published by Antonio, Almeida & Nunes (2019) in *Data in Brief*; cleaned and redistributed through the TidyTuesday project.
- **Target:** `is_canceled` (1 = canceled, 0 = not canceled). About **37%** of bookings are canceled.
- **Columns removed before modeling:**
  - `reservation_status` and `reservation_status_date` directly encode the outcome (leakage), so keeping them would give artificially perfect, meaningless results.
  - `agent` and `company` are ID codes with many categories (`company` is ~94% missing), and `country` has ~180 categories. Dropping `agent` and `company` changed scores by under 1%.
- **Features used:** the remaining 26 columns (17 numeric, 9 categorical).

## Success Metric

Optimizing primarily for **F1** on the canceled class, balancing **recall** and **precision**. (Revised from an earlier recall-first framing: optimizing recall in isolation risks a model that over-flags cancellations to catch every one, so F1 better reflects the trade-off between catching cancellations and avoiding unnecessary false alarms.)

## Approach

| Step | Notebook | What was done | Outcome |
|---|---|---|---|
| 1. EDA | `01_eda.ipynb`, `05_Final_Hotel_Cancellation.ipynb` | Missing values, class balance, cancellation rates by key columns, distributions, correlations | Lead time, deposit type, hotel and market segment stand out (see below) |
| 2. Baseline and model comparison | `02_Baseline_Model.ipynb` | Imputation + one-hot encoding pipeline; RandomForest vs XGBoost; 5-fold stratified shuffled cross-validation; feature importances | RF F1 0.815, XGBoost F1 0.779 with default settings |
| 3. Feature engineering | `03_Feature_Engineering.ipynb` | Added `cancel_ratio` (share of a guest's past bookings that were canceled) and `first_timer` (no booking history) | Scores moved by under 0.002, so the features did not help |
| 4. Hyperparameter tuning | `04_HyperParameter_Tuning.ipynb` | GridSearchCV and RandomizedSearchCV on both models, 80/20 stratified hold-out, selected by F1 | XGBoost improved clearly; RandomForest barely changed |
| 5. Final evaluation | `05_Final_Hotel_Cancellation.ipynb` | Final model, confusion matrix, rule baseline, feature importance, business conclusions | See Results |

Reusable preprocessing (`load_data`, `build_preprocessor`) lives in `src/preprocessing.py`.

## Results

### Model comparison

All scores are on the same held-out test set (23,878 bookings, canceled class). "Best CV F1" is the mean cross-validated F1 of each search's winning settings, measured on the training data only.

| Model | F1 | Recall | Precision | Best CV F1 |
|---|---|---|---|---|
| RandomForest, untuned | 0.8147 | 0.7665 | 0.8692 | n/a |
| RandomForest, GridSearch | 0.8148 | 0.7672 | 0.8687 | 0.8093 |
| RandomForest, RandomizedSearch | 0.8158 | 0.7682 | 0.8697 | 0.8103 |
| XGBoost, untuned | 0.7780 | 0.7176 | 0.8496 | n/a |
| **XGBoost, GridSearch (final)** | **0.8174** | **0.7843** | **0.8535** | **0.8149** |
| XGBoost, RandomizedSearch | 0.8199 | 0.7879 | 0.8546 | 0.8126 |

- **The final model was picked on cross-validated F1** (GridSearch XGBoost, 0.8149), not on the test scores. The RandomizedSearch XGBoost model scored almost identically (about 37 bookings different out of 23,878), so the choice has no practical effect.
- **RandomForest tuning found essentially its defaults.** The best settings were `unlimited depth` and `min_samples_split=2`, with more trees `(200 instead of 100)`.
- **Tuned XGBoost vs RandomForest is a trade-off, not a clear win.** XGBoost catches more cancellations (recall 0.78 vs 0.77) and gives up a little precision (0.85 vs 0.87). The F1 gap is within the noise of a single split.

### Final model on the test set

![Confusion matrix of the final XGBoost model](images/confusion_matrix.png)

| | Predicted kept | Predicted canceled |
|---|---|---|
| **Actually kept** | 13,842 | 1,191 (false alarms) |
| **Actually canceled** | 1,908 (missed) | 6,937 (caught) |

- Of the 8,845 bookings that really canceled, the model caught **6,937 (recall 78%)** and missed 1,908.
- Of the 8,128 bookings it flagged, **6,937 really canceled (precision 85%)**; 1,191 were false alarms.
- A flagged booking is about 2.3 times as likely to cancel as an average booking (85% vs 37%).
- Always guessing "kept" would be right 63% of the time and catch no cancellations.

### What a one-rule baseline achieves

Predicting "canceled" for every Non-Refund booking and "kept" for everything else gives precision 0.99, recall 0.33 and **F1 0.49**. The model's F1 of 0.82 comes from catching the two thirds of cancellations that deposit type cannot identify. It still relies heavily on `deposit_type`, so it is not independent of this rule.

### Feature importance

![Top 15 feature importances of the final XGBoost model](images/feature_importance.png)

About 80% of the model's importance sits on one column, `deposit_type = Non Refund`, followed by parking spaces and previous cancellations. This shows what the model relied on, not what causes cancellations. Lead time ranks low even though it shows a clear pattern in the EDA, because this measure reflects how the model's splits were credited, not how informative a column is on its own.

## What the Data Shows

- **Lead time:** cancellation rate climbs at every step, from about 10% for bookings made within a week of arrival, to 45% for 3-6 months ahead, to 68% for more than a year ahead.
- **Deposit type:** Non-Refund bookings are 12% of the data, are canceled 99% of the time, and account for about a third of all cancellations. This is the opposite of what a non-refundable deposit would suggest, and the data cannot say why. A commonly discussed explanation involves agency and online-agent bookings, but that is not verified here.
- **Hotel and channel:** the city hotel cancels at 42% against 28% for the resort; group bookings cancel at 61%.
- **Engagement protects:** guests with special requests, parking needs or booking changes are less likely to cancel (correlations of -0.23, -0.20 and -0.14).
- All correlations are below 0.3, so these are associations, not causes.

## Business Conclusions

The model produces a ranked list of upcoming bookings by cancellation risk. It should support planning, not replace it, because it still misses about one cancellation in five.

1. **Treat Non-Refund bookings as near-certain cancellations when forecasting.** Check with the revenue team why this happens before acting on it.
2. **Follow up on high-risk, far-ahead bookings.** A reconfirmation request or deposit reminder is a cheap action to test.
3. **Keep a buffer when overbooking.** About 22% of real cancellations were not flagged.
4. **Monitor group bookings and the city hotel,** which cancel at the highest rates.
5. **Use the model on the cancellations a simple rule cannot find.** Flagging Non-Refund alone catches 33% of cancellations; the model catches 78%.

## Limitations

- **Association, not causation.** Nothing here shows that changing a deposit policy would change guest behavior.
- **Costs are unknown.** F1 assumes a false alarm and a missed cancellation cost about the same. A hotel with real cost figures should adjust the decision threshold.
- **Random split, not chronological.** The data runs from 2015 to 2017, while a real hotel predicts future bookings from past ones.
- **Some inputs change after booking.** `booking_changes`, `total_of_special_requests` and `assigned_room_type` may not exist at the moment a booking is made, so real-world accuracy at booking time would likely be lower.
- **Heavy reliance on one column.** If a hotel changed how it sells non-refundable rates, the model would be affected.
- **Test set use during tuning.** An early tuning draft was scored on the test set. The search grids were then revised for reasons based on cross-validation (the defaults were missing from the grid, and winners sat at its edges), and the final model was chosen by cross-validated F1. The test set should still be read as a slightly less than perfectly clean estimate.
- **Small gaps between tuned models** (for example grid vs random search) are within the noise of a single split.
- **Scope.** Two hotels in Portugal, 2015-2017.

## What I'd Do Next

- **Chronological validation:** train on earlier arrival dates and test on the latest, a stricter and more realistic check.
- **Choose a decision threshold from real costs:** the latest submission of the Kaggle notebook (v2) shows how precision and recall trade off as the cutoff moves from 0.3 to 0.7. The       remaining step is to pick a cutoff using a hotel's actual cost of a false alarm versus a missed cancellation, validated on data the choice did not touch.
- **Recall-weighted scoring:** try `fbeta_score` with `beta=2` instead of plain F1.
- **Permutation importance:** measure how much the score drops when each column is shuffled, to check the heavy reliance on `deposit_type`.
- **A finer tuning pass** around the winning XGBoost region (depth, learning rate and trees together).
- **Imputation consistency:** `02_Baseline_Model.ipynb` used median imputation for numeric columns and `src/preprocessing.py` uses mean. Only `children` has missing values (4 rows), so there was no practical effect, but it should be standardized.

## Repository Structure

```
data/        hotel_bookings.csv (not committed, download from Kaggle)
notebooks/   01_eda, 02_Baseline_Model, 03_Feature_Engineering, 04_HyperParameter_Tuning, 05_Final_Hotel_Cancellation
src/         preprocessing.py (load_data, build_preprocessor)
images/      confusion_matrix.png, feature_importance.png
```

## How to Run

1. Download `hotel_bookings.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) into `data/`.
2. Create a Python 3.11 environment with `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn` and `jupyter`.
3. Run the notebooks from the `notebooks/` folder, in order. Notebook 04 takes roughly an hour because of the searches.
4. The Kaggle version of the final notebook has the preprocessing functions inlined, so it runs standalone. Results can differ slightly across library versions.
