# Employee Attrition Analysis: SQL + Python

An end-to-end people-analytics project: HR data is loaded into a relational SQLite database, explored with SQL and statistical tests, and used to train models that predict employee turnover. The analysis is framed around a question from industrial-organizational psychology: *which work conditions are associated with employees leaving, and do the patterns match what organizational research would expect?*

**Tech stack:** Python (pandas, scikit-learn, SciPy, seaborn/matplotlib), SQL (SQLite), Jupyter Notebook

---

## Data

- **Source:** IBM HR Analytics Employee Attrition & Performance dataset ("Revised" version): [download](https://github.com/shantanu1109/IBM-HR-Analytics-Employee-Attrition-and-Performance-Prediction/blob/main/DATASET/IBM-HR-Analytics-Employee-Attrition-and-Performance-Revised.csv)
- **Size:** 1,470 employees, 31 variables (demographics, role, pay, satisfaction ratings, tenure, overtime, attrition). 237 employees (16.1%) left.
- **Note:** A fictional dataset published by IBM for analytics practice, not real company data. It does not distinguish voluntary from involuntary turnover. The CSV is not included in this repo.

## Database Design

The flat CSV was normalized into two tables (one-to-one on `employee_id`, enforced with primary/foreign keys and explicit column types):

| Table | Contents |
|---|---|
| `employees` (13 columns) | Who the person is and where they sit: age, gender, marital status, education, department, job role and level, travel, commute distance, work history |
| `attrition_outcomes` (20 columns) | What is happening with them: pay, satisfaction and involvement ratings, work-life balance, performance, overtime, tenure at the company, and the `attrition` outcome |

The source file has no ID column, so `employee_id` is a synthetic key (1-1470) assigned by row order.

## Workflow

1. **Build the database:** create the schema and load both tables with `sqlite3` + pandas
2. **SQL analysis:** `JOIN`, `GROUP BY`, and `CASE WHEN` queries comparing attrition across department, role, pay, tenure, satisfaction, and overtime
3. **Exploratory analysis:** distribution and boxplot comparisons, satisfaction bar charts, and a chi-square test of gender vs. attrition
4. **Feature encoding:** binary variables to 0/1; ordinal variables (satisfaction, education, job level) to order-preserving integers; nominal variables (department, job role, marital status, education field) one-hot encoded with `drop_first=True`
5. **Modeling:** 80/20 train/test split; numeric features standardized with `StandardScaler` fit on the training set only (no leakage); logistic regression and random forest classifiers
6. **BI export:** SQL tables exported to CSV for Power BI / Tableau dashboards

## Key Findings

**SQL analysis (overall attrition: 16.1%)**

- **Overtime:** employees working overtime left at **30.5%** vs. **10.4%** for those who didn't
- **Combined risk group:** overtime *plus* low/medium job satisfaction left at **36.6%** (153 employees) vs. 13.7% for everyone else
- **Role and department:** Sales Representatives left at **39.8%**; Sales (20.6%) and Human Resources (19.0%) departments had higher attrition than R&D (13.8%)
- **Pay and tenure:** leavers averaged **$4,787/month** vs. **$6,833** for stayers, and **5.1 years** at the company vs. **7.4**
- **Satisfaction isn't the whole story:** 125 of the 237 leavers reported *High* or *Very High* job satisfaction
- **Gender:** no statistically significant association with attrition (chi-square = 1.12, p = 0.29)

**Predictive models (294-employee test set: 255 stayed, 39 left)**

| Model | Accuracy | Precision (leavers) | Recall (leavers) |
|---|---|---|---|
| Baseline: predict everyone stays | 86.7% | n/a | 0% |
| Logistic regression | 88.8% | 61% | 44% |
| Random forest | 87.8% | 80% | 10% |

- Only about 16% of employees leave, so **accuracy is misleading**: always predicting "stays" already scores 86.7%. Recall on leavers is the more meaningful measure.
- Logistic regression identified 17 of the 39 employees who left; the random forest identified only 4, despite similar overall accuracy.
- **Strongest logistic regression predictor:** overtime, followed by job role (Laboratory Technician, Sales Representative) and single marital status, relative to the reference categories.
- Tenure variables are strongly correlated with each other (r ≈ 0.6-0.8), so individual tenure coefficients should be interpreted cautiously. Random forest importances also favor continuous variables, so they are a rough guide only.

## Limitations

- Fictional, cross-sectional data: findings may not generalize to real organizations, and associations are not causal
- Class imbalance and a single train/test split: model results are indicative, not definitive
- Demographic variables are used for exploration only; any real-world use of an attrition model would need a fairness audit

## Next Steps

- Address class imbalance (class weights, decision-threshold tuning) and evaluate with ROC-AUC and cross-validation
- Build Power BI and Tableau dashboards from the exported tables

## How to Run

```bash
pip install pandas numpy scikit-learn scipy matplotlib seaborn jupyter
```

Download the CSV, update the file path in the data-loading cell of `Employee_Attrition.ipynb`, and run all cells. The notebook creates `attrition.db` at runtime.

```
├── Employee_Attrition.ipynb   # database build, SQL analysis, EDA, modeling
└── README.md
```

---

**Author:** [Your Name] · [LinkedIn](https://linkedin.com/in/your-profile) · [Email](mailto:you@example.com)
