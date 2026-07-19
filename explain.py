import joblib
import pandas as pd
import shap

# Load trained pipeline
pipeline = joblib.load("models/churn_pipeline.pkl")

# Load SHAP explainer (created in train.py)
try:
    explainer = joblib.load("models/shap_explainer.pkl")
except:
    explainer = None


def explain_prediction(customer_data: dict):

    if explainer is None:
        return ["SHAP explainer not available"]

    # Convert input to DataFrame
    input_df = pd.DataFrame([customer_data])

    # Transform data using pipeline preprocessing
    transformed = pipeline.named_steps["preprocessor"].transform(input_df)

    # Calculate SHAP values
    shap_values = explainer.shap_values(transformed)

    feature_names = pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    # Binary classification handling
    if isinstance(shap_values, list):
        values = shap_values[1][0]
    else:
        values = shap_values[0]

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": values
    })

    importance["Importance"] = importance["Importance"].abs()

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    top_features = importance.head(5)["Feature"].tolist()

    return top_features