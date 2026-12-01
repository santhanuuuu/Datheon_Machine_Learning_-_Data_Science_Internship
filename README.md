# Multi-Class Benchmark Classification Pipeline

## 1. Project Overview

This project implements an end-to-end Multi-Class Classification Pipeline using the Iris Flower Dataset.

The objective is to develop, train, evaluate, and compare two machine learning classification algorithms to predict the species of Iris flowers based on their physical measurements.

The two machine learning algorithms implemented are:

1. Logistic Regression
2. Decision Tree Classifier

The project covers the complete machine learning workflow, including data collection, exploratory data analysis, preprocessing, model training, performance evaluation, model comparison, model serialization, and prediction on new data.

## 2. Dataset Description

**Dataset:** Iris Flower Dataset

**Source:** [Iris CSV Dataset](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv)

The dataset contains measurements of three Iris flower species.

- Total samples: 150
- Total input features: 4
- Target variable: `species`
- Number of classes: 3

### Input Features

| Feature | Description |
|---|---|
| sepal_length | Sepal length in cm |
| sepal_width | Sepal width in cm |
| petal_length | Petal length in cm |
| petal_width | Petal width in cm |

### Target Classes

- Setosa
- Versicolor
- Virginica

Each species contains 50 samples.

## 3. Technologies and Libraries Used

The following technologies and Python libraries were used:

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## 4. Project Folder Structure

```text
Multi_Class_Benchmark_Classification/
│
├── data/
│   └── raw/
│       └── iris.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_classification_pipeline.ipynb
│
├── models/
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
│
├── reports/
│   ├── model_comparison.csv
│   └── roc_curves.png
│
├── README.md
└── requirements.txt
```

## 5. Project Workflow

The project follows these machine learning development stages:

1. Project setup and environment configuration
2. Dataset collection and loading
3. Exploratory Data Analysis (EDA)
4. Data inspection and missing-value checking
5. Feature and target separation
6. Label encoding of target classes
7. Train-test splitting
8. Feature scaling for Logistic Regression
9. Model training
10. Model evaluation
11. Confusion matrix visualization
12. Performance comparison
13. Multiclass ROC curve analysis
14. Model saving and serialization
15. Loading saved models
16. Prediction on new flower measurements

## 6. Machine Learning Models

Two classification algorithms were implemented and evaluated.

### 6.1 Logistic Regression

Logistic Regression is a supervised classification algorithm used to predict the probability of a sample belonging to different classes.

In this project, feature scaling was applied before training the Logistic Regression model.

### 6.2 Decision Tree Classifier

Decision Tree is a supervised machine learning algorithm that uses decision rules to classify input data.

The Decision Tree model was trained using the original input features without feature scaling.

## 7. Model Evaluation

Both models were evaluated using the test dataset.

The dataset was divided using an 80:20 train-test split with `random_state=42` and stratification.

The following evaluation metrics were calculated:

- Accuracy
- Precision
- Recall
- F1 Score

### 7.1 Model Performance Comparison

| Evaluation Metric | Logistic Regression | Decision Tree |
|---|---:|---:|
| Accuracy | 93.33% | 93.33% |
| Precision (Macro Average) | 93.33% | 93.33% |
| Recall (Macro Average) | 93.33% | 93.33% |
| F1 Score (Macro Average) | 93.33% | 93.33% |

Both models achieved the same overall performance on the selected test dataset.

### 7.2 Confusion Matrix Analysis

Confusion matrices were generated to visualize the classification performance of both models.

The results showed:

- Setosa: 10 correctly classified samples.
- Versicolor: 9 correctly classified samples.
- Virginica: 9 correctly classified samples.

Each model correctly classified 28 out of 30 test samples.

### 7.3 ROC Curve Analysis

Multiclass ROC analysis was performed using the One-vs-Rest (OvR) strategy.

The Area Under the Curve (AUC) was calculated separately for each Iris species.

#### Logistic Regression

| Class | AUC Score |
|---|---:|
| Setosa | 1.00 |
| Versicolor | 0.99 |
| Virginica | 0.99 |

#### Decision Tree

| Class | AUC Score |
|---|---:|
| Setosa | 1.00 |
| Versicolor | 0.92 |
| Virginica | 0.99 |

**ROC Analysis Conclusion:**

Both models demonstrated strong class discrimination.

Logistic Regression achieved better ROC performance for the Versicolor class, with an AUC of 0.99 compared with 0.92 for Decision Tree.

The ROC curves are saved in:

`reports/roc_curves.png`

## 8. Model Comparison

Both classification models achieved an accuracy of 93.33%.

However, Logistic Regression demonstrated stronger AUC performance for the Versicolor class.

Based on the observed results, both models performed well on the selected test dataset.

## 9. Model Saving and Serialization

The trained machine learning models and preprocessing objects were saved using the Joblib library.

The following files were generated:

- `logistic_regression.pkl`
- `decision_tree.pkl`
- `scaler.pkl`
- `label_encoder.pkl`

These saved files allow the trained models and preprocessing objects to be loaded and reused without retraining.

## 10. Prediction System

A prediction system was developed using the saved machine learning models.

The system accepts four input measurements:

1. Sepal length
2. Sepal width
3. Petal length
4. Petal width

Both saved models were tested using new flower measurements.

The prediction system successfully identified all three Iris species in the selected test examples:

- Setosa
- Versicolor
- Virginica

Both models produced matching predictions for these examples.

## 11. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone <https://github.com/santhanuuuu/Datheon_Machine_Learning_-_Data_Science_Internship.git>
```

### Step 2: Navigate to the Project Directory

```bash
cd Multi_Class_Benchmark_Classification
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Open Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Execute the Notebooks

Open and execute the notebooks in the following order:

1. `01_data_exploration.ipynb`
2. `02_classification_pipeline.ipynb`

Run the cells sequentially to reproduce the data exploration, preprocessing, model training, evaluation, and prediction workflow.

## 12. Conclusion

This project successfully demonstrates an end-to-end Multi-Class Classification Pipeline using the Iris Flower Dataset.

Two supervised machine learning algorithms, Logistic Regression and Decision Tree Classifier, were implemented and evaluated.

Both models achieved an accuracy of 93.33% on the selected test dataset.

The project also included confusion matrix visualization, classification reports, ROC curve analysis, model comparison, model serialization, and prediction on new flower measurements.

Through this project, practical experience was gained in data preprocessing, supervised machine learning, model evaluation, performance comparison, and building reusable classification pipelines.

## 13. Future Enhancements

The project can be extended through the following improvements:

- Implement additional classification algorithms such as Random Forest, K-Nearest Neighbors, and Support Vector Machines.
- Perform hyperparameter tuning.
- Apply cross-validation for more robust model evaluation.
- Develop an interactive prediction interface using Streamlit.
- Deploy the trained classification model as a web application.
- Compare additional evaluation metrics and model performance.

## 14. References

1. Iris Dataset: https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv
2. Scikit-learn Documentation: https://scikit-learn.org/
3. Pandas Documentation: https://pandas.pydata.org/docs/
4. Matplotlib Documentation: https://matplotlib.org/stable/
5. Seaborn Documentation: https://seaborn.pydata.org/
