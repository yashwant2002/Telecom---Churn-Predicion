# Customer Churn Prediction — No-Churn Telecom

Machine learning project (DataMites PM-PR-0017) for **No-Churn Telecom**, a European telecom operator whose churn rate is well above 10%. The goal is to find out what drives customers to leave, score customers by churn risk, and flag likely churners for retention campaigns.

## Project goals

1. Understand the variables that influence customers to churn.
2. Create **churn risk scores** to drive retention campaigns.
3. Create a **`CHURN-FLAG`** (YES = 1 / NO = 0) so email campaigns with offers can target likely churners and support can prioritise their tickets.

## Dataset

Source: MySQL table `telecom_churn_data`, loaded with `mysql.connector`.

- **Rows:** 243,553 customers, no missing values, no duplicates
- **Target:** `churn` (about 20% churned)

| Column | Description |
|---|---|
| `customer_id` | Unique customer identifier (not used as a feature) |
| `telecom_partner` | Operator (e.g. Reliance Jio, BSNL, Vodafone) |
| `gender`, `age` | Demographics |
| `state`, `city`, `pincode` | Location |
| `date_of_registration` | Registration date (converted to tenure) |
| `num_dependents`, `estimated_salary` | Household / income |
| `calls_made`, `sms_sent`, `data_used` | Usage |
| `churn` | 1 = churned, 0 = stayed |

## Approach

1. **EDA:** target balance, univariate and bivariate distributions, correlations
2. **Feature engineering:**
   - `date_of_registration` becomes `tenure_days`
   - added `total_activity`, `data_per_call`, `salary_per_member`
   - `customer_id`, `pincode` and `city` dropped
   - categoricals one-hot encoded
3. **Split:** 75% train / 25% test, stratified
4. **Model selection:** 9 algorithms compared by 5-fold CV ROC-AUC in a `StandardScaler` → `SMOTE` → model pipeline (Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, SVM, Naive Bayes, XGBoost)
5. **Tuning:** `GridSearchCV` on Logistic Regression, XGBoost and Gradient Boosting
6. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, ROC curves, confusion matrix
7. **Interpretation:** permutation importance
8. **Scoring:** `CHURN_RISK_SCORE`, `RISK_BAND` and `CHURN-FLAG` for every customer

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (tuned) | 0.482 | 0.202 | 0.536 | 0.293 | 0.505 |
| Naive Bayes | 0.471 | 0.201 | 0.549 | 0.294 | 0.504 |
| AdaBoost | 0.800 | 0.000 | 0.000 | 0.000 | 0.502 |
| K-Nearest Neighbors | 0.518 | 0.201 | 0.472 | 0.282 | 0.501 |
| XGBoost | 0.799 | 0.150 | 0.000 | 0.000 | 0.501 |
| Gradient Boosting (tuned) | 0.791 | 0.209 | 0.016 | 0.030 | 0.499 |
| Decision Tree | 0.560 | 0.200 | 0.400 | 0.267 | 0.498 |
| XGBoost (tuned) | 0.799 | 0.200 | 0.000 | 0.000 | 0.497 |

### Key findings

- **All models score a ROC-AUC of about 0.50**, which is the same as random guessing. The features in this dataset carry no usable churn signal.
- The ~80% accuracy of some models comes only from predicting "stay" for almost everyone (churn recall of 0).
- Churn rate by risk band is Low 19.9%, Medium 19.9%, High 20.7%, so the risk score does not separate customers.
- Permutation importance is negligible for every feature (the largest is about 0.003), and churn rate is flat across states, partners and genders.

### Interpretation

This is a data limitation, not a modelling failure. More tuning or different algorithms will not fix it. The current `CHURN_RISK_SCORE` and `CHURN-FLAG` should **not** be used to drive campaigns, because they perform no better than random targeting.

## Recommendations

- Verify how the `churn` label was created and whether it is reliable.
- Add behavioural data: monthly usage trends, complaints and customer-care calls, plan type and price, billing and recharge history, contract details, network quality.
- Re-run this pipeline on the richer data. The notebook can be reused as is.

## Project structure

```
.
├── notebook/
│   └── churn_prediction.ipynb
├── data/
├── images/
│   ├── eda_plots/
│   └── model_performance/
├── reports/
│   ├── churn_risk_scores.csv
│   └── churn_campaign_targets.csv
├── models/
│   └── churn_model.pkl
├── .env                 # database credentials (not committed)
└── README.md
```

## Setup

```bash
git clone <your-repo-url>
cd <your-repo>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn \
            mysql-connector-python python-dotenv joblib jupyter
```

Create a `.env` file in the project root with your database settings (use the variable names the notebook reads, including `TABLE_NAME`), and add `.env` to `.gitignore`. **Never commit database credentials.**

Then run:

```bash
jupyter notebook notebook/churn_prediction.ipynb
```

## Outputs

- `reports/churn_risk_scores.csv`: risk score, risk band and churn flag for every customer
- `reports/churn_campaign_targets.csv`: customers with `CHURN-FLAG = 1`, highest risk first
- `models/churn_model.pkl`: the saved best model and its feature list
- `images/`: EDA and model performance plots

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, matplotlib, seaborn, MySQL.