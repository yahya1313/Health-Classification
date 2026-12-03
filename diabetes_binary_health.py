# ==========================================
# 1) Libraries
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid")


# ==========================================
# 2) Load Dataset
# ==========================================

df = pd.read_csv(r"C:\Users\yahya\Desktop\datasets\diabetes_binary_health_indicators_BRFSS2015.csv")
print("Dataset Shape:", df.shape)

print(df.head())


# ==========================================
# 3) Basic Data Understanding
# ==========================================

print("\nDataset Information:")
df.info()

print("\nStatistical Description:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


# ==========================================
# 4) Check Target Distribution
# ==========================================

print("\nTarget Distribution:")
print(df["Diabetes_binary"].value_counts())

print("\nTarget Percentages:")
print(
    df["Diabetes_binary"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

sns.countplot(data=df, x="Diabetes_binary")
plt.title("Diabetes Target Distribution")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()


# ==========================================
# 5) Check Data Types and Unique Values
# ==========================================

print("\nData Types:")
print(df.dtypes)

print("\nUnique Values in Target:")
print(sorted(df["Diabetes_binary"].unique()))

print("\nUnique Values in Binary Features:")

binary_columns = [
    "Diabetes_binary",
    "HighBP",
    "HighChol",
    "CholCheck",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "DiffWalk",
    "Sex"
]

for col in binary_columns:
    if col in df.columns:
        print(col, sorted(df[col].dropna().unique()))


# ==========================================
# 6) Exploratory Data Analysis (EDA)
# ==========================================

# BMI Distribution

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="BMI", bins=30, kde=True)
plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Frequency")
plt.show()


# Age Distribution

plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="Age")
plt.title("Age Distribution")
plt.xlabel("Age Category")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.show()


# General Health Distribution

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="GenHlth")
plt.title("General Health Distribution")
plt.xlabel("General Health")
plt.ylabel("Count")
plt.show()


# Diabetes Rate by High Blood Pressure

highbp_rate = pd.crosstab(
    df["HighBP"],
    df["Diabetes_binary"],
    normalize="index"
) * 100

print("\nDiabetes Rate by High Blood Pressure:")
print(highbp_rate.round(2))

highbp_rate.plot(kind="bar", stacked=True, figsize=(8, 5))
plt.title("Diabetes Rate by High Blood Pressure")
plt.xlabel("High Blood Pressure (0 = No, 1 = Yes)")
plt.ylabel("Percentage")
plt.legend(["No Diabetes", "Diabetes"])
plt.show()


# Diabetes Rate by High Cholesterol

chol_rate = pd.crosstab(
    df["HighChol"],
    df["Diabetes_binary"],
    normalize="index"
) * 100

print("\nDiabetes Rate by High Cholesterol:")
print(chol_rate.round(2))

chol_rate.plot(kind="bar", stacked=True, figsize=(8, 5))
plt.title("Diabetes Rate by High Cholesterol")
plt.xlabel("High Cholesterol (0 = No, 1 = Yes)")
plt.ylabel("Percentage")
plt.legend(["No Diabetes", "Diabetes"])
plt.show()


# Diabetes Rate by Age

age_rate = pd.crosstab(
    df["Age"],
    df["Diabetes_binary"],
    normalize="index"
) * 100

print("\nDiabetes Rate by Age:")
print(age_rate.round(2))

age_rate.plot(kind="bar", stacked=True, figsize=(10, 5))
plt.title("Diabetes Rate by Age")
plt.xlabel("Age Category")
plt.ylabel("Percentage")
plt.legend(["No Diabetes", "Diabetes"])
plt.show()


# Correlation Heatmap

plt.figure(figsize=(16, 12))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0
)

plt.title("Feature Correlation Heatmap")
plt.show()


# ==========================================
# 7) Check BMI Outliers
# ==========================================

Q1 = df["BMI"].quantile(0.25)
Q3 = df["BMI"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df["BMI"] < lower_limit) |
    (df["BMI"] > upper_limit)
]

print("BMI Lower Limit:", lower_limit)
print("BMI Upper Limit:", upper_limit)
print("Number of BMI Outliers:", len(outliers))

# We will not remove these values automatically.
# They may represent real survey responses.


# ==========================================
# 8) Prepare Features and Target
# ==========================================

# X contains all input features.
# y contains the target column.

X = df.drop("Diabetes_binary", axis=1)
y = df["Diabetes_binary"]

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)


# ==========================================
# 9) Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts(normalize=True).round(3))

print("\nTesting Target Distribution:")
print(y_test.value_counts(normalize=True).round(3))


# ==========================================
# 10) Preprocessing
# ==========================================

# Scale numeric features.
# Binary features remain unchanged.

binary_features = [
    col for col in binary_columns
    if col != "Diabetes_binary" and col in X.columns
]

numeric_features = [
    col for col in X.columns
    if col not in binary_features
]

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

binary_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("binary", binary_pipeline, binary_features)
    ]
)


# ==========================================
# 11) Define Machine Learning Models
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42,
        max_iter=10000
    ),

    "Random Forest": RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=1
    )
}


# ==========================================
# 12) Hyperparameter Search Spaces
# ==========================================

parameter_spaces = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1, 10]
    },

    "Linear SVM": {
        "model__C": [0.01, 0.1, 1, 10]
    },

    "Random Forest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5, 10]
    }
}


# ==========================================
# 13) Use a Sample for Faster Tuning
# ==========================================

# Tuning on the complete dataset may be slow
# on a computer with limited RAM.
# We use a stratified sample for tuning only.

X_tune, _, y_tune, _ = train_test_split(
    X_train,
    y_train,
    train_size=min(30000, len(X_train)),
    random_state=42,
    stratify=y_train
)

print("Tuning Sample Shape:", X_tune.shape)


# ==========================================
# 14) Train, Tune and Evaluate Models
# ==========================================

results = []
trained_models = {}

for model_name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", model_name)
    print("=" * 50)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_spaces[model_name],
        n_iter=5,
        scoring="f1",
        cv=3,
        random_state=42,
        n_jobs=1,
        verbose=1
    )

    # Hyperparameter tuning
    search.fit(X_tune, y_tune)

    print("\nBest Parameters:")
    print(search.best_params_)

    # Refit best model using the complete training data
    best_model = search.best_estimator_
    best_model.fit(X_train, y_train)

    # Predictions
    y_pred = best_model.predict(X_test)

    # Probability predictions for ROC-AUC
    if model_name == "Linear SVM":
        y_prob = best_model.decision_function(X_test)
    else:
        y_prob = best_model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc
    })

    trained_models[model_name] = best_model

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    # Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        cmap="Blues"
    )

    plt.title(f"Confusion Matrix - {model_name}")
    plt.show()

    # ROC Curve
    RocCurveDisplay.from_predictions(
        y_test,
        y_prob
    )

    plt.title(f"ROC Curve - {model_name}")
    plt.show()


# ==========================================
# 15) Compare All Models
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1-Score",
    ascending=False
)

print("\nFinal Model Comparison:")
print(results_df.round(4))


# ==========================================
# 16) Visualize Model Comparison
# ==========================================

results_plot = results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
]

results_plot.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.show()


# ==========================================
# 17) Save Results
# ==========================================

results_df.to_csv(
    "diabetes_model_results.csv",
    index=False
)

print("Results saved successfully.")