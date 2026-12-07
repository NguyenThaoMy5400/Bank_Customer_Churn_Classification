# !pip install kaggle ydata-profiling xgboost imbalanced-learn -q

# --- CELL ---

import os
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from ydata_profiling import ProfileReport

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# RandomOverSampler dùng để xử lý mất cân bằng dữ liệu ở mức oversampling cơ bản
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay
)

from xgboost import XGBClassifier

RANDOM_STATE = 42
sns.set(style="whitegrid")

# --- CELL ---

from google.colab import drive, files
drive.mount('/content/drive')

# Define the path to your dataset
dataset_path = '/content/drive/MyDrive/ML/BTL/Datasets/Churn_Modelling.csv'
# Load the dataset
df = pd.read_csv(dataset_path)
df.head()


# --- CELL ---

print("Số dòng và số cột:", df.shape)

# --- CELL ---

df.info()

# --- CELL ---

df.describe()

# --- CELL ---

missing_values = df.isnull().sum().sort_values(ascending=False)
missing_values

# --- CELL ---

duplicate_count = df.duplicated().sum()
print("Số dòng bị trùng lặp:", duplicate_count)



# --- CELL ---

df["Exited"].value_counts()


# --- CELL ---

df["Exited"].value_counts(normalize=True) * 100

# --- CELL ---

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Exited")
plt.title("Phân phối biến mục tiêu Exited")
plt.xlabel("Exited")
plt.ylabel("Số lượng")
plt.show()

# --- CELL ---

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Gender", hue="Exited")
plt.title("Tỷ lệ churn theo giới tính")
plt.xlabel("Gender")
plt.ylabel("Số lượng")
plt.show()

gender_churn = df.groupby("Gender")["Exited"].mean().sort_values(ascending=False) * 100
gender_churn

# --- CELL ---

plt.figure(figsize=(7, 4))
sns.countplot(data=df, x="Geography", hue="Exited")
plt.title("Tỷ lệ churn theo khu vực")
plt.xlabel("Geography")
plt.ylabel("Số lượng")
plt.show()

geo_churn = df.groupby("Geography")["Exited"].mean().sort_values(ascending=False) * 100
geo_churn

# --- CELL ---

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Age", hue="Exited", kde=True, bins=30)
plt.title("Phân phối tuổi theo trạng thái churn")
plt.xlabel("Age")
plt.ylabel("Số lượng")
plt.show()



# --- CELL ---

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="CreditScore", hue="Exited", kde=True, bins=30)
plt.title("Phân phối CreditScore theo trạng thái churn")
plt.xlabel("CreditScore")
plt.ylabel("Số lượng")
plt.show()

plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="Exited", y="CreditScore")
plt.title("CreditScore theo trạng thái churn")
plt.xlabel("Exited")
plt.ylabel("CreditScore")
plt.show()

# --- CELL ---

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Balance", hue="Exited", kde=True, bins=30)
plt.title("Phân phối Balance theo trạng thái churn")
plt.xlabel("Balance")
plt.ylabel("Số lượng")
plt.show()

plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="Exited", y="Balance")
plt.title("Balance theo trạng thái churn")
plt.xlabel("Exited")
plt.ylabel("Balance")
plt.show()

# --- CELL ---

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="NumOfProducts", hue="Exited")
plt.title("Churn theo số lượng sản phẩm ngân hàng")
plt.xlabel("NumOfProducts")
plt.ylabel("Số lượng")
plt.show()

product_churn = df.groupby("NumOfProducts")["Exited"].mean().sort_values(ascending=False) * 100
product_churn

# --- CELL ---

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="IsActiveMember", hue="Exited")
plt.title("Churn theo trạng thái hoạt động của khách hàng")
plt.xlabel("IsActiveMember")
plt.ylabel("Số lượng")
plt.show()

active_churn = df.groupby("IsActiveMember")["Exited"].mean() * 100
active_churn

# --- CELL ---

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="HasCrCard", hue="Exited")
plt.title("Churn theo trạng thái có thẻ tín dụng")
plt.xlabel("HasCrCard")
plt.ylabel("Số lượng")
plt.show()

card_churn = df.groupby("HasCrCard")["Exited"].mean() * 100
card_churn

# --- CELL ---

numeric_df = df.select_dtypes(include=["int64", "float64"])

plt.figure(figsize=(10, 7))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Ma trận tương quan giữa các biến số")
plt.show()

# --- CELL ---

profile = ProfileReport(
    df.drop(columns=['RowNumber', 'CustomerId', 'Surname']),
    title='Churn Modelling — EDA Report',
    explorative=True,
    minimal=True
)
profile.to_notebook_iframe()

# --- CELL ---

from google.colab import files
files.download("bank_customer_churn_eda_report.html")

# --- CELL ---

df_model = df.copy()

drop_cols = ["RowNumber", "CustomerId", "Surname"]

for col in drop_cols:
    if col in df_model.columns:
        df_model = df_model.drop(columns=col)

df_model.head()

# --- CELL ---

X = df_model.drop(columns=["Exited"])
y = df_model["Exited"]

print("Kích thước X:", X.shape)
print("Kích thước y:", y.shape)

# --- CELL ---

categorical_features = ['Geography', 'Gender','HasCrCard','IsActiveMember']
numeric_features = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']

print("Biến phân loại:", categorical_features)
print("Biến số:", numeric_features)

# --- CELL ---

numeric_transformer = Pipeline(
    steps=[
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# --- CELL ---

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)

print("\nTỷ lệ class trong train:")
print(y_train.value_counts(normalize=True))

print("\nTỷ lệ class trong test:")
print(y_test.value_counts(normalize=True))

# --- CELL ---

def evaluate_model(model_name, model, X_test, y_test):
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_proba)
    else:
        y_proba = None
        roc_auc = np.nan

    results = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc
    }

    return results, y_pred, y_proba

# --- CELL ---

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

# --- CELL ---

log_reg_pipe = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("oversampler", RandomOverSampler(random_state=RANDOM_STATE)),
        ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ]
)

log_reg_param_grid = {
    "model__C": [0.01, 0.1, 1, 10],
    "model__solver": ["liblinear", "lbfgs"],
    "model__class_weight": [None, "balanced"]
}

log_reg_grid = GridSearchCV(
    estimator=log_reg_pipe,
    param_grid=log_reg_param_grid,
    scoring="recall",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

log_reg_grid.fit(X_train, y_train)

print("Best params Logistic Regression:")
print(log_reg_grid.best_params_)
print("Best CV Recall:", log_reg_grid.best_score_)

# --- CELL ---

dt_pipe = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("oversampler", RandomOverSampler(random_state=RANDOM_STATE)),
        ("model", DecisionTreeClassifier(random_state=RANDOM_STATE))
    ]
)

dt_param_grid = {
    "model__max_depth": [3, 5, 7, 10, None],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__class_weight": [None, "balanced"]
}

dt_grid = GridSearchCV(
    estimator=dt_pipe,
    param_grid=dt_param_grid,
    scoring="recall",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

dt_grid.fit(X_train, y_train)

print("Best params Decision Tree:")
print(dt_grid.best_params_)
print("Best CV Recall:", dt_grid.best_score_)

# --- CELL ---

rf_pipe = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("oversampler", RandomOverSampler(random_state=RANDOM_STATE)),
        ("model", RandomForestClassifier(random_state=RANDOM_STATE))
    ]
)

rf_param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None],
    "model__min_samples_split": [2, 5],
    "model__class_weight": [None, "balanced"]
}

rf_grid = GridSearchCV(
    estimator=rf_pipe,
    param_grid=rf_param_grid,
    scoring="recall",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

rf_grid.fit(X_train, y_train)

print("Best params Random Forest:")
print(rf_grid.best_params_)
print("Best CV Recall:", rf_grid.best_score_)

# --- CELL ---

gb_pipe = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("oversampler", RandomOverSampler(random_state=RANDOM_STATE)),
        ("model", GradientBoostingClassifier(random_state=RANDOM_STATE))
    ]
)

gb_param_grid = {
    "model__n_estimators": [100, 200],
    "model__learning_rate": [0.01, 0.05, 0.1],
    "model__max_depth": [2, 3, 5]
}

gb_grid = GridSearchCV(
    estimator=gb_pipe,
    param_grid=gb_param_grid,
    scoring="recall",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

gb_grid.fit(X_train, y_train)

print("Best params Gradient Boosting:")
print(gb_grid.best_params_)
print("Best CV Recall:", gb_grid.best_score_)

# --- CELL ---

tuned_models = {
    "Logistic Regression": log_reg_grid.best_estimator_,
    "Decision Tree": dt_grid.best_estimator_,
    "Random Forest": rf_grid.best_estimator_,
    "Gradient Boosting": gb_grid.best_estimator_
}

grid_results = []

for name, model in tuned_models.items():
    results, y_pred, y_proba = evaluate_model(name, model, X_test, y_test)
    grid_results.append(results)

grid_results_df = pd.DataFrame(grid_results)

grid_results_sorted = grid_results_df.sort_values(
    by=["Recall", "F1-score"],
    ascending=False
)

grid_results_sorted

# --- CELL ---

final_results_df = grid_results_sorted.copy()
final_results_df

# --- CELL ---

plt.figure(figsize=(12, 6))
sns.barplot(data=grid_results_df, x="Model", y="Recall")
plt.xticks(rotation=75)
plt.title("So sánh Recall giữa các mô hình sau GridSearchCV")
plt.xlabel("Mô hình")
plt.ylabel("Recall")
plt.show()

plt.figure(figsize=(12, 6))
sns.barplot(data=grid_results_df, x="Model", y="F1-score")
plt.xticks(rotation=75)
plt.title("So sánh F1-score giữa các mô hình sau GridSearchCV")
plt.xlabel("Mô hình")
plt.ylabel("F1-score")
plt.show()

plt.figure(figsize=(12, 6))
sns.barplot(data=grid_results_df, x="Model", y="ROC-AUC")
plt.xticks(rotation=75)
plt.title("So sánh ROC-AUC giữa các mô hình sau GridSearchCV")
plt.xlabel("Mô hình")
plt.ylabel("ROC-AUC")
plt.show()

# --- CELL ---

best_model_name = grid_results_sorted.iloc[0]["Model"]
best_model = tuned_models[best_model_name]

print("Mô hình có Recall tốt nhất:", best_model_name)

# --- CELL ---

y_pred_final = best_model.predict(X_test)

print(classification_report(y_test, y_pred_final))

# --- CELL ---

cm = confusion_matrix(y_test, y_pred_final)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# --- CELL ---

plt.figure(figsize=(7, 5))
RocCurveDisplay.from_estimator(best_model, X_test, y_test)
plt.title(f"ROC Curve - {best_model_name}")
plt.show()

# --- CELL ---

final_results_df.to_csv("gridsearch_model_results.csv", index=False)
files.download("gridsearch_model_results.csv")