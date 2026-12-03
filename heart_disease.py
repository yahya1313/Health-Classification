
# ============================================================
# HEART DISEASE UCI - MACHINE LEARNING PROJECT
# Same methodology used for Diabetes Dataset
# ============================================================


# ============================================================
# PART 0: IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

sns.set_theme(style="whitegrid")

RANDOM_STATE = 42

# Create output folder
os.makedirs("heart_outputs", exist_ok=True)


# ============================================================
# PART 1: DATA LOADING AND INSPECTION
# ============================================================

raw = pd.read_csv(r"C:\Users\yahya\Desktop\datasets\heart_disease_uci.csv")

print("Original Dataset Shape:", raw.shape)

print("\nFirst 5 Rows:")
print(raw.head())

print("\nDataset Information:")
raw.info()

print("\nMissing Values:")
print(raw.isnull().sum())

print("\nDuplicate Rows:", raw.duplicated().sum())

print("\nOriginal Target Distribution:")
print(raw["num"].value_counts().sort_index())


# ============================================================
# PART 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

# Age Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=raw, x="age", bins=20, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("heart_outputs/age_distribution.png")
plt.show()


# Original Target Distribution
plt.figure(figsize=(7, 4))
sns.countplot(data=raw, x="num")
plt.title("Original Heart Disease Distribution")
plt.xlabel("Disease Level")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("heart_outputs/original_target_distribution.png")
plt.show()


# Correlation Heatmap
numeric_data = raw.select_dtypes(include=np.number)

plt.figure(figsize=(12, 8))
sns.heatmap(
    numeric_data.corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("heart_outputs/correlation_heatmap.png")
plt.show()


# ============================================================
# PART 3: DATA CLEANING
# ============================================================

df = raw.copy()

# Remove unnecessary ID column
df = df.drop(columns=["id"], errors="ignore")

# Replace invalid zero measurements with missing values
# These values will be imputed inside the training pipeline
df["chol"] = df["chol"].replace(0, np.nan)
df["trestbps"] = df["trestbps"].replace(0, np.nan)

# Convert original target into binary classification
# 0 = No Disease
# Greater than 0 = Disease

df["disease"] = (df["num"] > 0).astype(int)

# Remove original target column
df = df.drop(columns=["num"])

print("\nShape After Cleaning:", df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nBinary Target Distribution:")
print(df["disease"].value_counts())

# Save cleaned dataset
df.to_csv("heart_disease_cleaned.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")


# ============================================================
# PART 4: LOAD CLEANED DATA
# ============================================================

# Models will use the cleaned dataset only

df = pd.read_csv("heart_disease_cleaned.csv")

print("\nLoaded Cleaned Dataset Shape:", df.shape)

print("\nCleaned Dataset Preview:")
print(df.head())


# ============================================================
# PART 5: DEFINE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["disease"])

y = df["disease"]

# Identify numerical and categorical columns

numeric_cols = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_cols = X.select_dtypes(
    exclude=np.number
).columns.tolist()

print("\nNumerical Columns:")
print(numeric_cols)

print("\nCategorical Columns:")
print(categorical_cols)


# ============================================================
# PART 6: TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# ============================================================
# PART 7: DATA PREPROCESSING
# ============================================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
])


# ============================================================
# PART 8: DEFINE CLASSIFICATION MODELS
# ============================================================

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=RANDOM_STATE
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        max_iter=10000,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1
    )
}


# ============================================================
# PART 9: HYPERPARAMETER TUNING
# ============================================================

parameter_spaces = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1, 10]
    },

    "Linear SVM": {
        "model__C": [0.01, 0.1, 1, 10]
    },

    "Random Forest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5]
    }
}


# ============================================================
# PART 10: MODEL TRAINING AND EVALUATION
# ============================================================

results = []

confusion_matrices = {}

best_models = {}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)


for model_name, model in models.items():

    print("\n======================================")
    print("Training:", model_name)
    print("======================================")

    # Create Pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Grid Search
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_spaces[model_name],
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    # Train and Tune Model
    search.fit(X_train, y_train)

    # Get Best Model
    best_model = search.best_estimator_

    best_models[model_name] = best_model

    print("\nBest Parameters:")
    print(search.best_params_)

    print("Best CV F1 Score:", search.best_score_)

    # Predictions
    y_pred = best_model.predict(X_test)

    # ROC-AUC Scores
    if model_name == "Linear SVM":
        y_score = best_model.decision_function(X_test)
    else:
        y_score = best_model.predict_proba(X_test)[:, 1]

    # Evaluation Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_score)

    # Save Results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "Best Parameters": str(search.best_params_)
    })

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    confusion_matrices[model_name] = cm

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["No Disease", "Disease"],
        zero_division=0
    ))

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("ROC-AUC:", roc_auc)

    # Plot Confusion Matrix
    plt.figure(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"]
    )

    plt.title(model_name + " - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    safe_name = model_name.replace(" ", "_")

    plt.savefig(
        "heart_outputs/" + safe_name + "_confusion_matrix.png"
    )

    plt.show()


# ============================================================
# PART 11: MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")

print(results_df)

# Save comparison table
results_df.to_csv(
    "heart_outputs/heart_model_comparison.csv",
    index=False
)


# ============================================================
# PART 12: COMPARISON VISUALIZATION
# ============================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

for metric in metrics:

    plt.figure(figsize=(8, 5))

    sns.barplot(
        data=results_df,
        x="Model",
        y=metric
    )

    plt.title("Model Comparison - " + metric)
    plt.xlabel("Model")
    plt.ylabel(metric)
    plt.ylim(0, 1)

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        "heart_outputs/" + metric.replace(" ", "_") + "_comparison.png"
    )

    plt.show()


# ============================================================
# PART 13: BEST MODEL
# ============================================================

best_model_name = results_df.iloc[0]["Model"]

print("\n========== BEST MODEL ==========")

print("Best Model:", best_model_name)

print(
    "Best F1 Score:",
    results_df.iloc[0]["F1 Score"]
)

print("\nPROJECT COMPLETED SUCCESSFULLY!")
