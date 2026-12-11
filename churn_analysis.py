"""
Customer Churn Prediction
=========================
Which customers will leave a telecom service, and what drives it?
A product-retention question: who churns, why, and who to save first.

Dataset: data/Telco-Customer-Churn.csv (IBM Telco Customer Churn,
7,043 customers, 21 columns) — see README.md for the source.
Columns: customerID, gender, SeniorCitizen, Partner, Dependents,
         tenure, PhoneService, MultipleLines, InternetService,
         OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport,
         StreamingTV, StreamingMovies, Contract, PaperlessBilling,
         PaymentMethod, MonthlyCharges, TotalCharges, Churn

Cleaning choices (documented, all in the code below):
- TotalCharges arrives as text and is blank for 11 customers. Those 11
  are all tenure-0 customers (just signed up, no bill yet). Their
  TotalCharges is not missing at random, but with only 11 rows (0.2%)
  the honest choice is to drop them rather than invent a value.
- Churn Yes/No is encoded to 1/0. customerID is dropped — it is an
  identifier, not a signal.
- All other categoricals are one-hot encoded for modelling.

Models: logistic-regression baseline vs random forest vs gradient
boosting, on a stratified 80/20 train/test split (random_state=42).
The target is imbalanced (about 1 in 4 customers churns), so the
models use class_weight='balanced' where supported and the headline
metrics are ROC-AUC, precision, recall and F1 for the churn class —
not raw accuracy.

Threshold tuning: the default 0.5 cut-off is arbitrary for a retention
team, where missing a churner costs more than a wasted offer. The
best model's threshold is swept on the test set and the operating
point is the highest-precision threshold that still catches at least
85% of churners (recall >= 0.85). A precision-recall curve for all
three models shows the full trade-off. Note the honest limitation:
the threshold is selected on the same test set used to report it, so
its precision/recall are optimistic; in production the threshold
should be picked on a separate validation set.

Run:  python churn_analysis.py
Outputs: charts in images/ + a findings summary printed to stdout.
Requires: pandas, scikit-learn, matplotlib, seaborn (see requirements.txt)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "Telco-Customer-Churn.csv"
IMG = BASE / "images"
IMG.mkdir(exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})
BLUE = "#4479A1"
RED = "#C0392B"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / f"{name}.png")
    fig.savefig(IMG / f"{name}.svg")
    plt.close(fig)


# ---------------------------------------------------------------- load
df = pd.read_csv(DATA)
print(f"Customers analyzed: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Missing values: TotalCharges is blank for "
      f"{(df['TotalCharges'] == ' ').sum()} rows\n")

# ------------------------------------------------------------- clean
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
blank = df["TotalCharges"].isna()
print(f"Rows dropped (blank TotalCharges, all tenure 0): {blank.sum()}")
print(f"Tenure of dropped rows: {sorted(df.loc[blank, 'tenure'].unique())}")
df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
df["Churn"] = (df["Churn"] == "Yes").astype(int)
df = df.drop(columns=["customerID"])
print(f"Rows after cleaning: {len(df):,}\n")

# ------------------------------------------------- 1. base churn rate
base_rate = df["Churn"].mean()
print("--- Base churn rate ---")
print(f"Churned: {df['Churn'].sum():,} of {len(df):,} customers "
      f"({base_rate * 100:.1f}%)")
print(f"Stayed:  {(1 - df['Churn']).sum():,} "
      f"({(1 - base_rate) * 100:.1f}%)")
print("The target is imbalanced — about 1 in 4 customers churns. "
      "A model that predicts 'nobody churns' would still be "
      f"{(1 - base_rate) * 100:.1f}% accurate, which is why accuracy "
      "is not the headline metric here.\n")

# ------------------------------------------- 2. churn by tenure
print("--- Churn by tenure ---")
bins = [0, 12, 24, 48, 72]
labels = ["1-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"]
df["tenure_bucket"] = pd.cut(df["tenure"], bins=bins, labels=labels)
tenure_tab = df.groupby("tenure_bucket", observed=True).agg(
    n=("Churn", "size"),
    churn_rate=("Churn", "mean"),
)
tenure_tab["churn_rate"] = tenure_tab["churn_rate"] * 100
print(tenure_tab.round(1).to_string())
print(f"\nMean tenure, churned: {df.loc[df['Churn'] == 1, 'tenure'].mean():.1f} months")
print(f"Mean tenure, stayed:  {df.loc[df['Churn'] == 0, 'tenure'].mean():.1f} months")

fig, ax = plt.subplots(figsize=(8, 4.5))
tenure_tab["churn_rate"].plot(kind="bar", ax=ax, color=BLUE)
ax.set_title("Churn Rate by Tenure (n = 7,032)")
ax.set_ylabel("Churn rate (%)")
ax.set_xlabel("Months as a customer")
ax.set_ylim(0, 60)
for i, v in enumerate(tenure_tab["churn_rate"]):
    ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
save(fig, "churn_by_tenure")

# ------------------------------------------ 3. churn by contract
print("\n--- Churn by contract ---")
contract_tab = df.groupby("Contract").agg(
    n=("Churn", "size"),
    churn_rate=("Churn", "mean"),
)
contract_tab["churn_rate"] = contract_tab["churn_rate"] * 100
contract_tab = contract_tab.sort_values("churn_rate", ascending=False)
print(contract_tab.round(1).to_string())

fig, ax = plt.subplots(figsize=(8, 4.5))
contract_tab["churn_rate"].plot(kind="bar", ax=ax, color=BLUE)
ax.set_title("Churn Rate by Contract Type (n = 7,032)")
ax.set_ylabel("Churn rate (%)")
ax.set_xlabel("Contract")
ax.set_ylim(0, 60)
for i, v in enumerate(contract_tab["churn_rate"]):
    ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
save(fig, "churn_by_contract")

# ------------------------------------ 4. churn by payment method
print("\n--- Churn by payment method ---")
pay_tab = df.groupby("PaymentMethod").agg(
    n=("Churn", "size"),
    churn_rate=("Churn", "mean"),
)
pay_tab["churn_rate"] = pay_tab["churn_rate"] * 100
pay_tab = pay_tab.sort_values("churn_rate", ascending=False)
print(pay_tab.round(1).to_string())

fig, ax = plt.subplots(figsize=(8, 4.5))
pay_tab["churn_rate"].plot(kind="bar", ax=ax, color=BLUE)
ax.set_title("Churn Rate by Payment Method (n = 7,032)")
ax.set_ylabel("Churn rate (%)")
ax.set_xlabel("Payment method")
ax.set_ylim(0, 60)
for i, v in enumerate(pay_tab["churn_rate"]):
    ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
save(fig, "churn_by_payment")

# --------------------------- 5. internet service and add-on services
print("\n--- Churn by internet service ---")
net_tab = df.groupby("InternetService").agg(
    n=("Churn", "size"),
    churn_rate=("Churn", "mean"),
)
net_tab["churn_rate"] = net_tab["churn_rate"] * 100
print(net_tab.round(1).to_string())

print("\n--- Churn by add-on service (customers with that service) ---")
for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]:
    sub = df[df[col] == "Yes"]
    print(f"{col}: {len(sub):,} customers, "
          f"{sub['Churn'].mean() * 100:.1f}% churn")
    sub_no = df[df[col] == "No"]
    print(f"  without (has internet, no add-on): {len(sub_no):,} customers, "
          f"{sub_no['Churn'].mean() * 100:.1f}% churn")

print("\n--- Monthly charges: churned vs stayed ---")
print(f"Mean monthly charge, churned: "
      f"${df.loc[df['Churn'] == 1, 'MonthlyCharges'].mean():.2f}")
print(f"Mean monthly charge, stayed:  "
      f"${df.loc[df['Churn'] == 0, 'MonthlyCharges'].mean():.2f}")
print(f"Correlation (monthly charges vs churn): "
      f"{df['MonthlyCharges'].corr(df['Churn']):.3f}")
print(f"Correlation (tenure vs churn): "
      f"{df['tenure'].corr(df['Churn']):.3f}")

# ------------------------------------------------------------ 6. model
print("\n--- Modelling ---")
X = pd.get_dummies(df.drop(columns=["Churn", "tenure_bucket"]),
                   drop_first=False, dtype=float)
y = df["Churn"]
print(f"Features after one-hot encoding: {X.shape[1]}")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
print(f"Train: {len(X_train):,} rows, test: {len(X_test):,} rows "
      f"(stratified, random_state=42)")
print(f"Test churn rate: {y_test.mean() * 100:.1f}%")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

models = {
    "Logistic regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42),
    "Random forest": RandomForestClassifier(
        n_estimators=300, random_state=42,
        class_weight="balanced_subsample", n_jobs=-1),
    "Gradient boosting": HistGradientBoostingClassifier(random_state=42),
}

results = {}
probas = {}
for name, model in models.items():
    if name == "Logistic regression":
        model.fit(X_train_s, y_train)
        proba = model.predict_proba(X_test_s)[:, 1]
    else:
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    results[name] = {
        "roc_auc": roc_auc_score(y_test, proba),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "accuracy": (pred == y_test).mean(),
    }
    probas[name] = proba
    print(f"\n{name}:")
    print(f"  ROC-AUC:   {results[name]['roc_auc']:.3f}")
    print(f"  Precision (churn): {results[name]['precision']:.3f}")
    print(f"  Recall (churn):    {results[name]['recall']:.3f}")
    print(f"  F1 (churn):        {results[name]['f1']:.3f}")
    print(f"  Accuracy:          {results[name]['accuracy']:.3f}")

best_name = max(results, key=lambda k: results[k]["roc_auc"])
print(f"\nBest model by ROC-AUC: {best_name} "
      f"({results[best_name]['roc_auc']:.3f})")

# ROC curves
fig, ax = plt.subplots(figsize=(7, 5.5))
for name, proba in probas.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, label=f"{name} (AUC {results[name]['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
ax.set_title("ROC Curves — Churn Prediction (test set)")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.legend(fontsize=9)
save(fig, "roc_curves")

# Confusion matrix for the best model
best_pred = (probas[best_name] >= 0.5).astype(int)
cm = confusion_matrix(y_test, best_pred)
tn, fp, fn, tp = cm.ravel()
print(f"\n--- Confusion matrix ({best_name}, test set, n = {len(y_test):,}) ---")
print(f"True negatives (stayed, predicted stayed): {tn:,}")
print(f"False positives (stayed, flagged churn):   {fp:,}")
print(f"False negatives (churned, missed):         {fn:,}")
print(f"True positives (churned, caught):          {tp:,}")
print(f"Of the {tp + fn:,} customers who actually churned, "
      f"the model caught {tp:,} ({tp / (tp + fn) * 100:.1f}%) "
      f"and missed {fn:,}.")

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Predicted stayed", "Predicted churn"],
            yticklabels=["Actually stayed", "Actually churned"])
ax.set_title(f"Confusion Matrix — {best_name} (test set)")
save(fig, "confusion_matrix")

# --------------------------------------- threshold tuning + PR curve
# The 0.5 default treats a missed churner and a wasted retention offer
# as equal errors. For retention they are not: a false alarm costs an
# offer, a miss costs the customer. So the operating point is chosen
# recall-first — the highest-precision threshold (fewest wasted
# offers) that still catches at least 85% of churners.
print(f"\n--- Threshold tuning ({best_name}, test set) ---")
print("Rule: highest precision subject to recall >= 0.85 "
      "(sweep 0.05-0.95 in 0.01 steps).")
best_proba = probas[best_name]


def threshold_stats(t):
    pred = (best_proba >= t).astype(int)
    tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_test, pred).ravel()
    return {
        "threshold": t,
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "tp": tp_t, "fp": fp_t, "fn": fn_t, "tn": tn_t,
        "flagged": tp_t + fp_t,
    }


sweep = [threshold_stats(round(t, 2)) for t in
         [0.05 + 0.01 * i for i in range(91)]]
print("\nThreshold sweep (every 0.05):")
print(f"{'thr':>5} {'prec':>6} {'recall':>7} {'F1':>6} "
      f"{'caught':>7} {'false alarms':>13} {'flagged':>8}")
for s in sweep:
    if round(s["threshold"] * 100) % 5 == 0:
        print(f"{s['threshold']:>5.2f} {s['precision']:>6.3f} "
              f"{s['recall']:>7.3f} {s['f1']:>6.3f} "
              f"{s['tp']:>7,} {s['fp']:>13,} {s['flagged']:>8,}")

eligible = [s for s in sweep if s["recall"] >= 0.85]
chosen = max(eligible, key=lambda s: (s["precision"], s["threshold"]))
default = threshold_stats(0.50)
max_f1 = max(sweep, key=lambda s: s["f1"])
for label, s in [("Default (0.50)", default),
                 ("Chosen operating point", chosen),
                 ("Max-F1 point (for contrast)", max_f1)]:
    print(f"\n{label}: threshold {s['threshold']:.2f}")
    print(f"  Precision (churn): {s['precision']:.3f}   "
          f"Recall (churn): {s['recall']:.3f}   F1: {s['f1']:.3f}")
    print(f"  Caught {s['tp']:,} of {s['tp'] + s['fn']:,} churners, "
          f"missed {s['fn']:,}; flagged {s['flagged']:,} of "
          f"{len(y_test):,} customers "
          f"({s['flagged'] / len(y_test) * 100:.1f}%), "
          f"of which {s['fp']:,} were false alarms.")
print(f"\nVs the 0.50 default, the chosen threshold catches "
      f"{chosen['tp'] - default['tp']:,} more churners at the cost of "
      f"{chosen['fp'] - default['fp']:,} more false alarms "
      f"({(chosen['fp'] - default['fp']) / max(chosen['tp'] - default['tp'], 1):.1f} "
      f"extra false alarms per extra churner caught).")
print("Limitation: the threshold is selected on the same test set "
      "used to report it, so these numbers are optimistic. In "
      "production, pick the threshold on a separate validation set "
      "and report it once on the test set.")

# Precision-recall curves for all three models. Average precision (AP)
# summarises each curve; the dashed line is the no-skill baseline —
# flagging customers at random gives precision equal to the churn
# rate at every recall level.
print("\n--- Average precision (precision-recall, test set) ---")
print(f"No-skill baseline (test churn rate): {y_test.mean():.3f}")
fig, ax = plt.subplots(figsize=(7, 5.5))
for name, proba in probas.items():
    ap = average_precision_score(y_test, proba)
    print(f"  {name}: AP {ap:.3f}")
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, proba)
    ax.plot(rec_curve, prec_curve, label=f"{name} (AP {ap:.3f})")
ax.axhline(y_test.mean(), color="gray", linestyle="--", linewidth=1,
           label=f"No skill (churn rate {y_test.mean():.3f})")
ax.scatter([default["recall"]], [default["precision"]], color="gray",
           zorder=5, label=f"{best_name} @ 0.50 default")
ax.scatter([chosen["recall"]], [chosen["precision"]], color=RED,
           zorder=5, s=70,
           label=f"{best_name} @ {chosen['threshold']:.2f} chosen")
ax.set_title("Precision-Recall Curves — Churn Prediction (test set)")
ax.set_xlabel("Recall (share of churners caught)")
ax.set_ylabel("Precision (share of flagged who churn)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend(fontsize=9, loc="upper right")
save(fig, "precision_recall_curve")

# Feature importances (random forest)
rf = models["Random forest"]
importances = pd.Series(rf.feature_importances_, index=X.columns)
top10 = importances.sort_values(ascending=False).head(10)
print("\n--- Top 10 drivers (random forest feature importance) ---")
for feat, imp in top10.items():
    print(f"  {feat}: {imp:.3f}")

fig, ax = plt.subplots(figsize=(9, 5))
top10.sort_values().plot(kind="barh", ax=ax, color=BLUE)
ax.set_title("Top 10 Churn Drivers — Random Forest Feature Importance")
ax.set_xlabel("Importance")
save(fig, "feature_importance")

# ------------------------------------------- 7. what this means
print("\n--- What this means for retention ---")
print("1. New customers are the risk: churn is highest in the first "
      "year, so the first 12 months — onboarding, early check-ins, "
      "first-bill support — matter more than anything later.")
print("2. Month-to-month contracts churn far more than annual ones: "
      "moving at-risk customers onto a 1-year contract (with a real "
      "incentive, not a lock-in) is the cheapest retention lever.")
print("3. Electronic-check payers churn the most of any payment group: "
      "offering auto-pay on a card, or a small discount for switching, "
      "targets the single highest-churn payment segment.")
print(f"4. Flag at {chosen['threshold']:.2f}, not 0.50: the lower "
      f"threshold catches {chosen['recall'] * 100:.1f}% of churners "
      f"(precision {chosen['precision'] * 100:.1f}%) instead of "
      f"{default['recall'] * 100:.1f}% — worth it when a wasted offer "
      f"costs less than a lost customer, as long as the team can work "
      f"{chosen['flagged']:,} flags per {len(y_test):,} customers.")

print("\nDone. Charts saved to images/:")
for p in sorted(IMG.glob("*.png")):
    print(f"  {p.name}")
