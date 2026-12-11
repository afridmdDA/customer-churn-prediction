# Customer Churn Prediction

Which customers will leave a telecom service, and what drives it? A
product-retention question: who churns, why, and who to save first.
Built with Python, pandas, scikit-learn, and seaborn.

## The question

A telecom company loses about 1 in 4 customers. The question is not
just *who* will leave, but *why* — so the retention team can act on
the right customers with the right offer, instead of discounting
everyone.

This analysis tests three things against the data: is churn driven by
how long a customer has been around, by the contract and payment
setup, or by the service itself (internet type, add-ons, price)?

## The data

`data/Telco-Customer-Churn.csv` — the IBM Telco Customer Churn
dataset, 7,043 customers, 21 columns, downloaded from the public
mirror at
https://github.com/IBM/telco-customer-churn-on-icp4d (file
`data/Telco-Customer-Churn.csv`). The same dataset is also on Kaggle
("Telco Customer Churn") and the UCI Machine Learning Repository.

| Column | Description |
|---|---|
| customerID | Unique customer identifier |
| gender | Male / Female |
| SeniorCitizen | 0 / 1 |
| Partner | Yes / No |
| Dependents | Yes / No |
| tenure | Months as a customer |
| PhoneService | Yes / No |
| MultipleLines | Yes / No / No phone service |
| InternetService | DSL / Fiber optic / No |
| OnlineSecurity | Yes / No / No internet service |
| OnlineBackup | Yes / No / No internet service |
| DeviceProtection | Yes / No / No internet service |
| TechSupport | Yes / No / No internet service |
| StreamingTV | Yes / No / No internet service |
| StreamingMovies | Yes / No / No internet service |
| Contract | Month-to-month / One year / Two year |
| PaperlessBilling | Yes / No |
| PaymentMethod | Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic) |
| MonthlyCharges | Monthly bill, $ |
| TotalCharges | Total billed to date, $ |
| Churn | Yes / No — the target |

Cleaning: `TotalCharges` arrives as text and is blank for 11
customers. All 11 are tenure-0 customers (just signed up, no bill
yet). With only 11 rows (0.2%) the honest choice is to drop them
rather than invent a value. After cleaning: **7,032 customers**.
`Churn` is encoded Yes = 1 / No = 0, and `customerID` is dropped —
it is an identifier, not a signal.

## How to run

```bash
pip install -r requirements.txt
python churn_analysis.py
```

This prints the full findings to the terminal and saves 7 charts to
`images/` (each as `.png` and `.svg`).

## Findings

### 1. Churn is 26.6% overall — and a model that predicts "nobody churns" is 73.4% accurate

| | Customers | Share |
|---|---|---|
| Churned | 1,869 | 26.6% |
| Stayed | 5,163 | 73.4% |

The target is imbalanced: about 1 in 4 customers churns. That is why
accuracy is not the headline metric in this project — a model that
predicts "nobody churns" scores 73.4% accuracy and catches zero
churners. ROC-AUC, precision, recall, and F1 for the churn class are
what matters.

### 2. New customers are the risk — churn falls steeply with tenure

| Tenure | Customers | Churn rate |
|---|---|---|
| 1–12 months | 2,175 | 47.7% |
| 13–24 months | 1,024 | 28.7% |
| 25–48 months | 1,594 | 20.4% |
| 49–72 months | 2,239 | 9.5% |

- **Nearly half of first-year customers leave (47.7%)**, versus
  **9.5%** of customers past four years — a 5x gap.
- Mean tenure of churned customers: **18.0 months**. Mean tenure of
  customers who stayed: **37.7 months**.
- Correlation between tenure and churn: **−0.354**.

![Churn rate by tenure](images/churn_by_tenure.svg)

### 3. Month-to-month contracts churn 15x more than two-year ones

| Contract | Customers | Churn rate |
|---|---|---|
| Month-to-month | 3,875 | 42.7% |
| One year | 1,472 | 11.3% |
| Two year | 1,685 | 2.8% |

- A customer on a month-to-month contract churns at **42.7%**;
  on a two-year contract, **2.8%**.
- The contract is the single biggest structural lever in the data —
  bigger than any service feature.

![Churn rate by contract](images/churn_by_contract.svg)

### 4. Electronic-check payers and fiber customers churn the most

| Payment method | Customers | Churn rate |
|---|---|---|
| Electronic check | 2,365 | 45.3% |
| Mailed check | 1,604 | 19.2% |
| Bank transfer (automatic) | 1,542 | 16.7% |
| Credit card (automatic) | 1,521 | 15.3% |

- **Electronic-check payers churn at 45.3%** — about 3x the rate of
  customers on automatic credit-card payments (15.3%). Every
  automatic payment method sits under 20%.
- Fiber-optic customers churn at **41.9%**, versus **19.0%** for DSL
  and **7.4%** for customers with no internet service.
- Churned customers pay more: mean monthly charge **$74.44** for
  churners vs **$61.31** for customers who stayed. Correlation
  between monthly charges and churn: **0.193**.

### 5. Add-on services protect — streaming does not

| Service | Churn with it | Churn without it |
|---|---|---|
| OnlineSecurity | 14.6% | 41.8% |
| TechSupport | 15.2% | 41.6% |
| OnlineBackup | 21.6% | 39.9% |
| DeviceProtection | 22.5% | 39.1% |
| StreamingTV | 30.1% | 33.5% |
| StreamingMovies | 30.0% | 33.7% |

"Without it" means customers who have internet service but don't have
the add-on — customers with no internet service are in neither group.

- Customers with OnlineSecurity churn at **14.6%** versus **41.8%**
  without it; TechSupport shows the same pattern (**15.2%** vs
  **41.6%**).
- Streaming TV and movies barely matter (about 30% churn either
  way). The protective services are the security and support ones,
  not entertainment.

### 6. The models: logistic regression wins on AUC, and recall is the trade-off

Stratified 80/20 train/test split (random_state=42): 5,625 train,
1,407 test, test churn rate 26.6%. 45 features after one-hot
encoding. Logistic regression uses `class_weight='balanced'` and
random forest uses `class_weight='balanced_subsample'`; gradient
boosting is unweighted.

| Model | ROC-AUC | Precision (churn) | Recall (churn) | F1 (churn) | Accuracy |
|---|---|---|---|---|---|
| Logistic regression | 0.835 | 0.491 | 0.797 | 0.608 | 0.726 |
| Gradient boosting | 0.826 | 0.610 | 0.527 | 0.565 | 0.785 |
| Random forest | 0.813 | 0.622 | 0.476 | 0.539 | 0.784 |

- **Best model by ROC-AUC: logistic regression, 0.835.** Gradient
  boosting (0.826) and random forest (0.813) do not beat it — the
  simpler model wins here.
- Honest note on accuracy: logistic regression's raw accuracy
  (**72.6%**) is *below* the 73.4% a "nobody churns" prediction
  gets. Accuracy is the wrong metric on an imbalanced target; the
  model earns its keep on recall.
- The trade-off is real: logistic regression catches **79.7%** of
  churners but only **49.1%** of the customers it flags actually
  churn. Random forest is more precise (**62.2%**) but catches only
  **47.6%** of churners. For a retention team, catching churners
  matters more than being right about every flag — a wrongly flagged
  customer just gets a retention offer.

![ROC curves](images/roc_curves.svg)

Confusion matrix for logistic regression on the test set (n = 1,407):

| | Predicted stayed | Predicted churn |
|---|---|---|
| Actually stayed | 724 | 309 |
| Actually churned | 76 | 298 |

- Of the **374** customers who actually churned, the model caught
  **298 (79.7%)** and missed **76**.
- Of the **607** customers it flagged, **298** actually churned and
  **309** stayed anyway.

### 7. Threshold tuning: flag at 0.41, not the 0.50 default

The 0.50 cut-off above is a software default, not a business decision:
it treats a missed churner and a wasted retention offer as equal
errors. For a retention team they are not — a false alarm costs an
offer, a miss costs the customer. So the logistic-regression
threshold was swept from 0.05 to 0.95 (0.01 steps) on the test set,
with a recall-first rule: **the highest-precision threshold that
still catches at least 85% of churners**.

| Operating point | Threshold | Precision | Recall | F1 | Churners caught | Flagged | False alarms |
|---|---|---|---|---|---|---|---|
| Default | 0.50 | 0.491 | 0.797 | 0.608 | 298 / 374 | 607 (43.1%) | 309 |
| **Chosen (recall ≥ 85%)** | **0.41** | **0.454** | **0.864** | **0.595** | **323 / 374** | **712 (50.6%)** | **389** |
| Max F1 (for contrast) | 0.62 | 0.560 | 0.709 | 0.626 | 265 / 374 | 473 (33.6%) | 208 |

- At **0.41** the model catches **323 of 374 churners (86.4%)** and
  misses **51**, versus 298 caught and 76 missed at the default.
- The price is workload: **712 of 1,407 customers flagged (50.6%)**,
  of which **389** are false alarms. Versus the default, that is
  **25 more churners caught for 80 more false alarms — 3.2 extra
  false alarms per extra churner caught**. That trade fits retention
  only if an offer is cheap relative to a lost customer and the team
  can actually work half the customer base; if flag capacity is the
  binding constraint, the max-F1 point (0.62) flags a third of
  customers at 56.0% precision but lets recall fall to 70.9%.
- The precision-recall curve shows why there is no free lunch here:
  past roughly 80% recall, every extra churner caught costs several
  false alarms, and precision falls toward the 26.6% churn-rate
  baseline as recall approaches 100%.

![Precision-recall curves](images/precision_recall_curve.svg)

Average precision (the area summary of each curve) ranks the models
slightly differently from ROC-AUC: gradient boosting **0.633**,
logistic regression **0.617**, random forest **0.587**, against a
no-skill baseline of **0.266** (the test churn rate). Gradient
boosting is the most precise ranker at low recall; logistic
regression was still threshold-tuned here because it has the best
ROC-AUC and the highest recall in the operating range a retention
team would use.

Honest limitation: the threshold was selected on the same test set
used to report it, so the 0.41 precision/recall numbers are
optimistic. In production the threshold should be picked on a
separate validation set and reported once on the test set.

### 8. Top churn drivers

Random forest feature importance (top 10):

| Feature | Importance |
|---|---|
| TotalCharges | 0.141 |
| tenure | 0.131 |
| MonthlyCharges | 0.122 |
| Contract_Month-to-month | 0.076 |
| Contract_Two year | 0.039 |
| OnlineSecurity_No | 0.036 |
| TechSupport_No | 0.031 |
| PaymentMethod_Electronic check | 0.029 |
| InternetService_Fiber optic | 0.026 |
| OnlineBackup_No | 0.018 |

- The top three are **TotalCharges, tenure, and MonthlyCharges** —
  the money-and-time story: newer customers paying more leave first.
  Note that TotalCharges is mostly tenure × monthly charges, so it
  is a proxy for those two, not a separate cause.
- After the money variables, the drivers are the same ones the EDA
  found: month-to-month contracts, no OnlineSecurity, no
  TechSupport, electronic-check payment, and fiber optic.

![Top churn drivers](images/feature_importance.svg)

## What this means for retention

1. **Save customers in year one.** Churn is 47.7% in the first 12
   months and 9.5% after four years. Onboarding, early check-ins,
   and first-bill support matter more than anything later — a
   customer who survives year one mostly stays.
2. **Move at-risk customers onto annual contracts.** Month-to-month
   churns at 42.7% versus 2.8% on two-year contracts. An annual
   contract with a real incentive (not a lock-in) is the cheapest
   retention lever in the data.
3. **Fix the payment method.** Electronic-check payers churn at
   45.3%, the highest of any payment group. Offering auto-pay on a
   card — or a small discount for switching — targets the single
   highest-churn payment segment, and every automatic method sits
   under 20% churn.
4. **Flag at 0.41, not 0.50.** The tuned threshold catches 86.4% of
   churners at 45.4% precision, versus 79.7% recall at the default —
   worth it when a wasted offer costs less than a lost customer, as
   long as the team can work 712 flags per 1,407 customers.

## Files

```
customer-churn-prediction/
├── churn_analysis.py   # full analysis + modelling: EDA, 3 models, findings
├── requirements.txt    # pandas, scikit-learn, matplotlib, seaborn
├── README.md
├── data/
│   └── Telco-Customer-Churn.csv   # 7,043 customers (IBM Telco dataset)
└── images/
    ├── churn_by_tenure.png / .svg
    ├── churn_by_contract.png / .svg
    ├── churn_by_payment.png / .svg
    ├── roc_curves.png / .svg
    ├── precision_recall_curve.png / .svg
    ├── confusion_matrix.png / .svg
    └── feature_importance.png / .svg
```
