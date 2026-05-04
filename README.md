# Credit Card Default Prediction with Deep Neural Networks

A cost-aware, fairness-audited machine learning system for consumer credit risk. This project builds and evaluates deep neural network models to predict next-month credit card default, with explicit attention to both predictive performance and demographic fairness.

---

## Business Problem

Credit card default imposes direct losses through unpaid balances and collection costs. Early identification of at-risk customers enables targeted interventions — outreach, credit limit adjustments, or payment plan offers — before losses are realized.

Rather than optimizing for accuracy, this project uses a **cost-weighted decision rule** that reflects the asymmetric consequence of errors in a credit context:

- **False negative** (missed default): the bank absorbs a credit loss — estimated at **10× the cost** of a false positive.
- **False positive** (unnecessary intervention): operational cost, typically recoverable.

The classification threshold is selected on validation data to minimize `10·FN + 1·FP`.

---

## Dataset

[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) — 30,000 Taiwan credit card holders, 23 features, binary outcome (default next month). Overall default rate: ~22%.

Features include credit limit, demographic variables, six months of repayment status codes, bill statement amounts, and payment amounts.

---

## Approach

| Stage | Description |
|---|---|
| **Baseline DNN** | 23→64→32→1 MLP, standardized raw features, cost-optimized threshold |
| **Interpretability** | Permutation feature importance to identify key drivers and proxy discrimination risks |
| **Fairness audit** | `fairlearn` MetricFrame — selection rate, TPR, FPR by gender at baseline |
| **Post-processing experiment** | Group-specific TPR-matching thresholds (evaluated, not recommended for production) |
| **Enhanced model development** | Feature engineering + architecture search across 6 DNN configurations |
| **Final model selection** | Lowest validation cost among models meeting gender equalized-odds ≤ 0.05 |
| **Multi-dimensional fairness audit** | Age, education, marital status in addition to gender |

---

## Key Results

| Metric | Baseline DNN | Final Model | Change |
|---|---|---|---|
| Test AUC | 0.7675 | 0.7743 | +0.007 |
| Test Expected Cost | 4,300 | 4,152 | −148 (−3.4%) |
| Equalized Odds Diff. (Gender) | 0.0708 | 0.0092 | −87% |

**Final model**: `engineered_no_sex_wide_bn_weighted` — 128→64→32 MLP with batch normalization, log-transformed monetary features, one-hot encoded categoricals, derived utilization ratio, `SEX` removed, and class weighting (`pos_weight=3.5`). Classification threshold: τ = 0.23.

**Fairness caveat**: The model meets the gender equalized-odds target (< 0.05). Gaps for age, education, and marital status exceed the threshold and are flagged for monitoring.

---

## Project Structure

```
PS3/
├── credit_default_dnn.ipynb          # Main analysis notebook
├── default of credit card clients.xls # Source data (UCI dataset)
└── README.md
```

---

## Requirements

```
python >= 3.9
torch >= 2.0
scikit-learn >= 1.3
fairlearn >= 0.10
pandas >= 2.0
numpy >= 1.24
openpyxl
```

Install with:

```bash
pip install torch scikit-learn fairlearn pandas numpy openpyxl
```

---

## How to Run

```bash
git clone <repo-url>
cd <repo-directory>
pip install torch scikit-learn fairlearn pandas numpy openpyxl
jupyter notebook credit_default_dnn.ipynb
```

Run all cells from top to bottom. Training uses early stopping and completes in a few minutes on CPU.

---

## Fairness Methodology

Fairness is assessed using `fairlearn`'s `MetricFrame`. The primary metric is **equalized odds difference** — the maximum of the TPR gap and FPR gap across groups. Equalized odds is preferred over demographic parity because base default rates differ by group; conditioning on the true outcome provides a more meaningful comparison of model behavior across demographics.

A **multi-dimensional audit** covers gender, age (bucketed into <30 / 30–50 / >50), education level, and marital status. Single-attribute audits are supplemented with a discussion of intersectional risks.

---

## Limitations & Next Steps

- Results come from a single random seed and train/val split — a repeated-seed or cross-validation stability check is recommended before production deployment.
- Removing `SEX` from the model eliminates direct disparate treatment but does not eliminate proxy discrimination through correlated features such as `LIMIT_BAL` or `EDUCATION`.
- The 10:1 cost ratio is an assumption. Risk and Operations teams should calibrate it with firm monetary estimates.
- Intersectional fairness (e.g., gender × age subgroups) is not fully evaluated.
- Model probabilities should be checked for calibration (Brier score, calibration curve) before use in expected-value calculations.
- Any adverse credit action informed by model output should be reviewed for compliance with applicable fair lending laws.
