\# Datheon Machine Learning \& Data Science Internship



Two completed tasks from the Datheon ML \& Data Science internship: a multi-class classification pipeline and a regression pipeline for house price prediction.



\## Tasks completed



\### 1. Iris Classification Pipeline (`iris\_classification/`)

A multi-class classification pipeline on the Iris dataset, comparing Logistic Regression and Decision Tree models with scaling, label encoding, and ROC-curve evaluation.



\*\*How to run:\*\*

1\. `cd iris\_classification`

2\. `pip install -r requirements.txt`

3\. Open `notebooks/01\_data\_exploration.ipynb` and `notebooks/02\_classification\_pipeline.ipynb` in Jupyter and run all cells.



\*\*Sample output:\*\* see `reports/roc\_curves.png` and `reports/model\_comparison.csv`.



\### 2. House Price Prediction (`house\_price\_prediction/`)

A regression pipeline predicting median house values from the California Housing dataset. Compares Linear Regression, Ridge, and Lasso (with GridSearchCV-tuned alphas), including missing-value imputation, feature engineering, and residual diagnostics.



\*\*How to run:\*\*

1\. `cd house\_price\_prediction`

2\. `python -m venv .venv` then activate it (`.venv\\Scripts\\Activate.ps1` on Windows)

3\. `pip install -r requirements.txt`

4\. Open `notebooks/housing\_price\_prediction.ipynb` in Jupyter, restart the kernel, and run all cells.



\*\*Sample output:\*\* see `results/model\_comparison.csv` and `results/figures/actual\_vs\_predicted.png`.



\## Tools used

Python, pandas, scikit-learn (LinearRegression, Ridge, Lasso, LogisticRegression, DecisionTreeClassifier, GridSearchCV), matplotlib, seaborn, Jupyter.



\## What I learned and would improve

\- Built end-to-end ML pipelines with proper preprocessing (imputation, scaling, encoding) inside scikit-learn `Pipeline`/`ColumnTransformer` to avoid data leakage.

\- Learned to diagnose unexpected results (e.g. a missing-value split anomaly in the housing task) by isolating and testing the mechanism directly rather than assuming a bug.

\- Next steps: add a baseline model for the housing task, try tree-based models (Random Forest) for comparison, and add stratified sampling by income category.

