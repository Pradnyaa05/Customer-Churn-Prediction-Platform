from explain import explain_prediction
import joblib
import pandas as pd

pipeline = joblib.load("models/churn_pipeline.pkl")


def predict_customer(customer_data: dict):

    input_df = pd.DataFrame([customer_data])

    prediction = pipeline.predict(input_df)[0]

    probability = pipeline.predict_proba(input_df)[0][1]

    reasons = explain_prediction(customer_data)

    return {

        "prediction": int(prediction),

        "label":
            "Customer Will Churn"
            if prediction == 1
            else "Customer Will Stay",

        "probability": round(float(probability), 4),

        "top_reasons": reasons

    }