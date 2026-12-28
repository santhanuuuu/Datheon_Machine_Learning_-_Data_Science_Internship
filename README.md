# Datheon Machine Learning & Data Science Internship

Four completed tasks from the Datheon ML & Data Science internship: two supervised learning pipelines on tabular data (classification and regression), one classification pipeline on imbalanced tabular data, and one NLP sentiment classifier.

## Tasks completed

### 1. Iris Classification Pipeline (`iris_classification/`)
A multi-class classification pipeline on the Iris dataset, comparing Logistic Regression and Decision Tree models with scaling, label encoding, and ROC-curve evaluation.

**How to run:**
1. `cd iris_classification`
2. `pip install -r requirements.txt`
3. Open `notebooks/01_data_exploration.ipynb` and `notebooks/02_classification_pipeline.ipynb` in Jupyter and run all cells.

**Sample output:** see `reports/roc_curves.png` and `reports/model_comparison.csv`.

### 2. House Price Prediction (`house_price_prediction/`)
A regression pipeline predicting median house values from the California Housing dataset. Compares a Dummy (mean) baseline against Linear Regression, Ridge, and Lasso (with GridSearchCV-tuned alphas), including missing-value imputation, feature engineering, and residual diagnostics.

**How to run:**
1. `cd house_price_prediction`
2. `python -m venv .venv` then activate it (`.venv\Scripts\Activate.ps1` on Windows)
3. `pip install -r requirements.txt`
4. Open `notebooks/housing_price_prediction.ipynb` in Jupyter, restart the kernel, and run all cells.

**Sample output:** see `results/model_comparison.csv` and `results/figures/actual_vs_predicted.png`.

### 3. Customer Churn Prediction (`customer_churn_prediction/`)
A classification pipeline predicting telecom customer churn from the Telco Customer Churn dataset. Compares Random Forest (`class_weight="balanced"`) and XGBoost (`scale_pos_weight≈2.77`) to handle class imbalance, with ROC-AUC/recall/precision comparison, a cutoff analysis (0.3/0.5/0.7), a confusion matrix, and the top-10 feature importances.

**How to run:**
1. `cd customer_churn_prediction`
2. `python -m venv .venv` then activate it
3. `pip install -r requirements.txt`
4. Open `notebooks/churn_prediction.ipynb` in Jupyter, restart the kernel, and run all cells (dataset already included in `data/raw/`).

**Sample output:** see `results/roc_curves.png`, `results/confusion_matrix.png`, `results/feature_importances.png`.
**Results:** Random Forest ROC-AUC 0.823, XGBoost ROC-AUC 0.839 (both above the 0.80 target).

### 4. Customer Review Sentiment Classifier (`sentiment_classification/`)
An NLP sentiment classifier on Yelp reviews (1-star vs. 5-star), using TF-IDF (`max_features=5000, ngram_range=(1,2)`) and comparing Naive Bayes, Logistic Regression, and Logistic Regression with `class_weight="balanced"`. Includes a `predict_sentiment()` function for live text input, an analysis of misclassified reviews, and a chart of the top-15 strongest positive/negative words.

**How to run:**
1. `cd sentiment_classification`
2. `python -m venv .venv` then activate it
3. `pip install -r requirements.txt`
4. Open `notebooks/sentiment_classification.ipynb` in Jupyter, restart the kernel, and run all cells (dataset already included in `data/raw/`).

**Sample output:** see `results/confusion_matrix.png` and `results/top_words.png`.
**Results:** Logistic Regression (balanced) reaches 94.1% accuracy and finds 94.0% of negative reviews, vs. 26.7% for a default Naive Bayes model.

## Tools used
Python, pandas, scikit-learn (LinearRegression, Ridge, Lasso, LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, GridSearchCV, TfidfVectorizer, MultinomialNB), XGBoost, matplotlib, seaborn, Jupyter.

## What I learned and would improve
- Built end-to-end ML pipelines with proper preprocessing (imputation, scaling, encoding, TF-IDF) inside scikit-learn `Pipeline`/`ColumnTransformer` to avoid data leakage.
- Learned to handle class imbalance across both tabular data (`class_weight="balanced"`, `scale_pos_weight`) and text data, and why accuracy alone is misleading on imbalanced targets — a model that always predicts the majority class can look deceptively good.
- Learned to diagnose unexpected results (e.g. a missing-value split anomaly in the housing task) by isolating and testing the mechanism directly rather than assuming a bug.
- Next steps: try tree-based models for the housing task, add stratified sampling by income category, extend the sentiment classifier to the full 1–5 star range with an ordinal or multi-class setup, and tune the churn model's cutoff with real retention-cost data.
