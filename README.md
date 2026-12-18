# Bank Customer Churn Classification

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bankcustomerchurnclassification.streamlit.app/)

> Vietnamese version: [README_Vi.md](README_Vi.md)

## 1. Introduction

**Bank Customer Churn Classification** is an end-to-end Machine Learning project built to predict customer churn on a 10,000-record banking dataset (20.37% churn rate). It covers exploratory data analysis (EDA) with `ydata-profiling`, a leak-free preprocessing and class-imbalance pipeline using `ColumnTransformer` (`StandardScaler`, `OneHotEncoder`) and `RandomOverSampler` inside `ImbPipeline`, and hyperparameter tuning across four classification models via 5-fold `StratifiedKFold` `GridSearchCV` optimizing for `Recall`. **Gradient Boosting** achieved the best test performance with **76.66% Recall**, **61.30% F1-score**, **86.58% ROC-AUC**, and **80.30% Accuracy**. Beyond the training notebook [Bank_Customer_Churn_Classification.ipynb](Bank_Customer_Churn_Classification.ipynb), the system is packaged into a containerized web application using **FastAPI**, **Streamlit**, and **Docker Compose**, and deployed live:

- **Live Demo:** [https://bankcustomerchurnclassification.streamlit.app/](https://bankcustomerchurnclassification.streamlit.app/)

Target variable:

- `Exited = 0`: customer stays
- `Exited = 1`: customer churns

## 2. Dataset

The notebook uses `Churn_Modelling.csv`.

Dataset source:

Kaggle: <https://www.kaggle.com/datasets/aakash50897/churn-modellingcsv>

### 2.1. Dataset Size

Based on the saved notebook outputs:

- Rows: `10,000`
- Columns: `14`
- Target column: `Exited`

### 2.2. Original Columns

- `RowNumber`
- `CustomerId`
- `Surname`
- `CreditScore`
- `Geography`
- `Gender`
- `Age`
- `Tenure`
- `Balance`
- `NumOfProducts`
- `HasCrCard`
- `IsActiveMember`
- `EstimatedSalary`
- `Exited`

### 2.3. Data Types

Confirmed in the notebook:

- `object`: `Surname`, `Geography`, `Gender`
- `int64`: 9 columns
- `float64`: 2 columns

### 2.4. Data Quality

Results from the notebook:

- no missing values;
- no duplicate rows.

## 3. Current Notebook Workflow

1. Install required libraries in Google Colab.
2. Mount Google Drive and load the CSV file.
3. Inspect dataset shape, descriptive statistics, and sample rows.
4. Perform manual EDA with charts.
5. Generate an automated HTML EDA report with `ydata_profiling`.
6. Drop identifier columns.
7. Split features `X` and target `y`.
8. Build the preprocessing pipeline.
9. Split into train/test sets using `stratify`.
10. Add `RandomOverSampler` into `ImbPipeline`.
11. Run `GridSearchCV` across 4 models.
12. Evaluate tuned models on the test set.
13. Select the best model by `Recall`, then `F1-score`.
14. Plot the `Confusion Matrix` and `ROC Curve`.
15. Export the final comparison table to CSV.
16. Summarize findings, current limitations, and future work.

## 4. Data Loading in the Notebook

The notebook is currently written for Google Colab:

```python
from google.colab import drive, files
drive.mount('/content/drive')
dataset_path = '/content/drive/MyDrive/ML/BTL/Datasets/Churn_Modelling.csv'
df = pd.read_csv(dataset_path)
```

It also uses `files.download(...)` to download output files locally.

## 5. Exploratory Data Analysis (EDA)

### 5.1. Target Distribution

Class counts in the notebook:

- `Exited = 0`: `7963`
- `Exited = 1`: `2037`

Percentages:

- Non-churn: `79.63%`
- Churn: `20.37%`

This class imbalance explains why `Recall` is prioritized during model optimization.

### 5.2. Existing EDA Plots

The notebook visualizes churn relationships against:

- `Exited`
- `Gender`
- `Geography`
- `Age`
- `CreditScore`
- `Balance`
- `NumOfProducts`
- `IsActiveMember`
- `HasCrCard`
- Correlation matrix of numerical features

### 5.3. Automated EDA Report

The notebook generates an HTML report:

```text
bank_customer_churn_eda_report.html
```

using:

```python
profile = ProfileReport(
    df,
    title="Bank Customer Churn - EDA Report",
    explorative=True
)
profile.to_file("bank_customer_churn_eda_report.html")
```

## 6. Data Preprocessing

### 6.1. Dropping Unnecessary Columns

The notebook drops 3 identifier columns:

- `RowNumber`
- `CustomerId`
- `Surname`

### 6.2. Feature and Target Split

After dropping identifier columns:

- `X` shape: `(10000, 10)`
- `y` shape: `(10000,)`

### 6.3. Feature Grouping

Categorical features:

- `Geography`
- `Gender`
- `HasCrCard`
- `IsActiveMember`

Numerical features:

- `CreditScore`
- `Age`
- `Tenure`
- `Balance`
- `NumOfProducts`
- `EstimatedSalary`

Note: `HasCrCard` and `IsActiveMember` are treated as categorical features and encoded using `OneHotEncoder`.

### 6.4. `ColumnTransformer`

The preprocessing pipeline is defined as:

```python
numeric_transformer = Pipeline(
    steps=[("scaler", StandardScaler())]
)

categorical_transformer = Pipeline(
    steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)
```

## 7. Train/Test Split

The notebook uses:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)
```

Saved outputs:

- Train size: `(8000, 10)`
- Test size: `(2000, 10)`
- Train class ratio: class 0 = `0.79625`, class 1 = `0.20375`
- Test class ratio: class 0 = `0.7965`, class 1 = `0.2035`

## 8. Handling Class Imbalance

All tuned models use the pipeline structure:

```text
preprocessor -> RandomOverSampler -> model
```

This ensures:

- preprocessing is fitted only on the training data within each CV fold;
- oversampling is applied only to the training fold;
- data leakage from validation/test sets into training is prevented.

## 9. Hyperparameter Tuning with GridSearchCV

The notebook tunes 4 models:

1. `LogisticRegression`
2. `DecisionTreeClassifier`
3. `RandomForestClassifier`
4. `GradientBoostingClassifier`

Cross-validation strategy:

```python
StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
```

Optimization metric:

```python
scoring="recall"
```

### 9.1. Best Parameters & CV Scores

#### Logistic Regression

- `model__C = 1`
- `model__solver = 'lbfgs'`
- `model__class_weight = None`
- Best CV Recall: `0.6901840490797546`

#### Decision Tree

- `model__max_depth = 5`
- `model__min_samples_split = 2`
- `model__min_samples_leaf = 4`
- `model__class_weight = None`
- Best CV Recall: `0.7539877300613497`

#### Random Forest

- `model__n_estimators = 200`
- `model__max_depth = 5`
- `model__min_samples_split = 2`
- `model__class_weight = None`
- Best CV Recall: `0.7049079754601226`

#### Gradient Boosting

- `model__n_estimators = 100`
- `model__learning_rate = 0.1`
- `model__max_depth = 2`
- Best CV Recall: `0.7398773006134969`

## 10. Test Set Evaluation

Results are sorted by `Recall` descending, then `F1-score` descending:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.803000 | 0.510638 | 0.766585 | 0.612967 | 0.865834 |
| Decision Tree | 0.774000 | 0.466165 | 0.761671 | 0.578358 | 0.847119 |
| Logistic Regression | 0.716000 | 0.391069 | 0.710074 | 0.504363 | 0.778086 |
| Random Forest | 0.793000 | 0.493892 | 0.695332 | 0.577551 | 0.852518 |

## 11. Best Model

Selected model:

- `Gradient Boosting`

Reasons:

- Highest `Recall`: `0.766585`
- Highest `F1-score`: `0.612967`
- Highest `ROC-AUC`: `0.865834`

### 11.1. Classification Report

Saved results in the notebook:

- Class `0`: precision `0.93`, recall `0.81`, f1-score `0.87`
- Class `1`: precision `0.51`, recall `0.77`, f1-score `0.61`
- Overall accuracy: `0.80`
- Weighted avg: precision `0.85`, recall `0.80`, f1-score `0.82`

## 12. Notebook Outputs

The notebook exports the evaluation table:

```python
final_results_df.to_csv("gridsearch_model_results.csv", index=False)
```

and downloads it via:

```python
files.download("gridsearch_model_results.csv")
```

It also generates:

- `bank_customer_churn_eda_report.html`

## 13. Libraries Used

The notebook installs:

```bash
pip install kaggle ydata-profiling xgboost imbalanced-learn -q
```

Main imported libraries:

- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `imbalanced-learn`
- `ydata-profiling`
- `xgboost`

Note: `xgboost` is installed/imported, but the current notebook does not train an XGBoost model.

## 14. Current Limitations

- **Notebook dependency on Google Colab:** Data loading and file downloads in the notebook rely on `drive.mount()` and `files.download()`, so the notebook cannot run directly on a local machine without path adjustments (however, model training for the web app has been separated into `model/train.py` for standalone local execution).
- **No baseline model for comparison:** The notebook jumps directly to `GridSearchCV` on a `RandomOverSampler` pipeline without evaluating a baseline model (default parameters, no oversampling) to quantify the exact improvement.
- **Overfitting risk from `RandomOverSampler`:** Randomly duplicating minority class (`Exited = 1`) samples in each training fold can cause the model to overfit repeated observations and contributes to a relatively low class `1` precision (`0.51`, meaning a noticeable false-positive rate).
- **Unoptimized classification threshold:** Both the notebook and the deployed application use the default `0.5` threshold via `predict()`, without tuning the decision threshold against the Precision–Recall curve or business retention costs.
- **Lack of model explainability (`Feature Importance`):** The notebook does not include feature importance analysis (such as `feature_importances_`, Permutation Importance, or SHAP) to explain which factors contribute most to customer churn.

## 15. How to Run Locally & Deployment

### Run the Web Application with Docker Compose
```bash
docker-compose up --build
```
- Streamlit Web UI: [http://localhost:8501](http://localhost:8501)
- FastAPI Docs (Swagger UI): [http://localhost:8000/docs](http://localhost:8000/docs)

### Run the Standalone Streamlit App
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Re-train the Model Locally
```bash
cd model
python train.py
```

*(If you want to run `Bank_Customer_Churn_Classification.ipynb` locally instead of Google Colab, remove the `google.colab` calls such as `drive.mount(...)` and `files.download(...)`, and load the dataset directly with `df = pd.read_csv("Churn_Modelling.csv")`.)*

## 16. Future Work

- Add a baseline model and systematically compare: no oversampling, `RandomOverSampler`, `SMOTE`, and `class_weight="balanced"`.
- Perform decision threshold tuning using the Precision–Recall Curve to balance churn detection rate against retention campaign costs.
- Add `Feature Importance` / `SHAP` analysis to the notebook and surface visual prediction explanations in the web UI.
- Experiment with stronger tabular algorithms such as `XGBoost`, `LightGBM`, and `CatBoost`.

## 17. Author

```text
Author : Nguyen Thi Thao My
Project: Bank Customer Churn Classification
```

## 18. License

```text
MIT License
```
