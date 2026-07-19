import os
import json
import joblib
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import shap
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

warnings.filterwarnings("ignore")

# =====================================================
# CREATE REQUIRED FOLDERS
# =====================================================

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# =====================================================
# LOAD DATASET
# =====================================================

DATA_PATH = "data/churn.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("DATASET LOADED")
print("=" * 60)
print(df.head())

# =====================================================
# BASIC CLEANING
# =====================================================

# Remove spaces
df.replace(" ", np.nan, inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Fill missing values
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Remove customerID
if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

# Convert target variable
df["Churn"] = df["Churn"].map(
    {
        "No": 0,
        "Yes": 1
    }
)

print("\nMissing Values\n")
print(df.isnull().sum())

# =====================================================
# FEATURES & TARGET
# =====================================================

X = df.drop("Churn", axis=1)
y = df["Churn"]

# =====================================================
# DETECT COLUMN TYPES
# =====================================================

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

print("\nCategorical Features")
print(categorical_features)

print("\nNumeric Features")
print(numeric_features)

# Save feature names
joblib.dump(
    X.columns.tolist(),
    "models/feature_columns.pkl"
)

# =====================================================
# PREPROCESSING
# =====================================================

numeric_transformer = Pipeline(
    steps=[
        (
            "scaler",
            StandardScaler()
        )
    ]
)

categorical_transformer = Pipeline(
    steps=[
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_transformer,
            numeric_features
        ),
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# =====================================================
# MODELS
# =====================================================

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

    "Decision Tree":
        DecisionTreeClassifier(
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=250,
            random_state=42
        ),

    "XGBoost":
        XGBClassifier(
            random_state=42,
            eval_metric="logloss"
        )

}

results = {}

best_model = None
best_pipeline = None
best_name = None
best_accuracy = 0

# =====================================================
# TRAINING LOOP
# =====================================================

print("\n" + "=" * 60)
print("TRAINING MODELS")
print("=" * 60)

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    # Create pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    # Train
    pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = pipeline.predict(X_test)

    # Probabilities (if available)
    if hasattr(pipeline, "predict_proba"):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
    else:
        y_prob = None

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    if y_prob is not None:
        roc_auc = roc_auc_score(y_test, y_prob)
    else:
        roc_auc = None

    results[model_name] = {
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1, 4),
        "ROC AUC": round(roc_auc, 4) if roc_auc else None
    }

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    if roc_auc:
        print(f"ROC AUC   : {roc_auc:.4f}")

    # Save best model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_pipeline = pipeline
        best_name = model_name

# =====================================================
# BEST MODEL
# =====================================================

print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)

print(f"Model    : {best_name}")
print(f"Accuracy : {best_accuracy:.4f}")

# =====================================================
# SAVE BEST MODEL
# =====================================================

joblib.dump(
    best_pipeline,
    "models/best_model.pkl"
)

print("\nBest model saved to models/best_model.pkl")

# =====================================================
# SAVE METRICS
# =====================================================

with open("outputs/metrics.json", "w") as f:
    json.dump(results, f, indent=4)

model_info = {
    "Best Model": best_name,
    "Accuracy": round(best_accuracy, 4)
}

with open("outputs/model_info.json", "w") as f:
    json.dump(model_info, f, indent=4)

print("Metrics saved.")

# =====================================================
# CONFUSION MATRIX
# =====================================================

best_predictions = best_pipeline.predict(X_test)

cm = confusion_matrix(
    y_test,
    best_predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()

plt.title("Confusion Matrix")

plt.savefig(
    "outputs/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Confusion Matrix saved.")

# =====================================================
# ROC CURVE
# =====================================================

if hasattr(best_pipeline, "predict_proba"):

    RocCurveDisplay.from_estimator(
        best_pipeline,
        X_test,
        y_test
    )

    plt.title("ROC Curve")

    plt.savefig(
        "outputs/roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("ROC Curve saved.")


# =====================================================
# SAVE MODEL COMPARISON
# =====================================================

comparison_df = pd.DataFrame(results).T

comparison_df = comparison_df.sort_values(
    by="Accuracy",
    ascending=False
)

comparison_df.to_csv(
    "outputs/model_comparison.csv"
)

print("\nModel comparison saved.")

print("\n")
print("=" * 60)
print(comparison_df)
print("=" * 60)

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

print("\nGenerating Feature Importance...")

try:

    classifier = best_pipeline.named_steps["classifier"]

    preprocessor = best_pipeline.named_steps["preprocessor"]

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(classifier, "feature_importances_"):

        importance = classifier.feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        importance_df.to_csv(
            "outputs/feature_importance.csv",
            index=False
        )

        plt.figure(figsize=(10, 8))

        top_features = importance_df.head(15)

        plt.barh(
            top_features["Feature"],
            top_features["Importance"]
        )

        plt.gca().invert_yaxis()

        plt.xlabel("Importance")

        plt.title(f"{best_name} Feature Importance")

        plt.tight_layout()

        plt.savefig(
            "outputs/feature_importance.png",
            dpi=300
        )

        plt.close()

        print("Feature importance saved.")

except Exception as e:

    print("Feature importance skipped:", e)

# =====================================================
# SHAP EXPLAINABILITY
# =====================================================

print("\nGenerating SHAP explanation...")

# try:

#     import shap

#     transformed_data = best_pipeline.named_steps[
#         "preprocessor"
#     ].transform(X_train)

#     classifier = best_pipeline.named_steps[
#         "classifier"
#     ]

#     if hasattr(classifier, "feature_importances_"):

#         explainer = shap.TreeExplainer(classifier)

#         shap_values = explainer.shap_values(
#             transformed_data
#         )

#         plt.figure()

#         shap.summary_plot(
#             shap_values,
#             transformed_data,
#             feature_names=best_pipeline.named_steps[
#                 "preprocessor"
#             ].get_feature_names_out(),
#             show=False
#         )

#         plt.tight_layout()

#         plt.savefig(
#             "outputs/shap_summary.png",
#             dpi=300
#         )

#         plt.close()

#         joblib.dump(
#             explainer,
#             "models/shap_explainer.pkl"
#         )

#         print("SHAP summary saved.")

#     else:

#         print("SHAP skipped (model does not support TreeExplainer).")

# except Exception as e:

#     print("SHAP skipped:", e)

transformed_data = best_pipeline.named_steps[
    "preprocessor"
].transform(X_train)

classifier = best_pipeline.named_steps[
    "classifier"
]

if isinstance(classifier, LogisticRegression):

    explainer = shap.LinearExplainer(
        classifier,
        transformed_data
    )

elif hasattr(classifier, "feature_importances_"):

    explainer = shap.TreeExplainer(classifier)

else:

    explainer = None

if explainer is not None:

    shap_values = explainer.shap_values(transformed_data)

    joblib.dump(
        explainer,
        "models/shap_explainer.pkl"
    )

# =====================================================
# SAVE COMPLETE PIPELINE
# =====================================================

joblib.dump(
    best_pipeline,
    "models/churn_pipeline.pkl"
)

print("\nPipeline saved.")

# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"\nBest Model : {best_name}")
print(f"Accuracy   : {best_accuracy:.4f}")

print("\nGenerated Files:\n")

print("models/")
print("   best_model.pkl")
print("   churn_pipeline.pkl")
print()
print("outputs/")
print("   metrics.json")
print("   model_info.json")
print("   model_comparison.csv")
print("   confusion_matrix.png")
print("   roc_curve.png")
print("   feature_importance.csv")
print("   feature_importance.png")
print("   shap_summary.png")

print("\nReady for FastAPI 🚀")