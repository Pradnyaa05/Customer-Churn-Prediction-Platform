# 📊 Intelligent Customer Churn Prediction Platform

An end-to-end Machine Learning application that predicts whether a telecom customer is likely to churn using multiple classification algorithms. The project provides a FastAPI backend for prediction services, a Streamlit frontend for interactive predictions, and model explainability using SHAP.

---

## 🚀 Features

- Predict customer churn using Machine Learning
- Compare multiple ML algorithms
- Automatic best model selection
- REST API built with FastAPI
- Interactive frontend using Streamlit
- Explainable AI using SHAP
- Model evaluation and visualization
- Swagger API documentation

---

## 🛠️ Tech Stack

### Programming Language
- Python

### Backend
- FastAPI
- Uvicorn

### Frontend
- Streamlit

### Machine Learning
- Scikit-learn
- XGBoost

### Data Processing
- Pandas
- NumPy

### Visualization
- Matplotlib
- SHAP

---

# 📁 Project Structure

```
Customer-Churn-Prediction-Platform/
│
├── app.py
├── train.py
├── predict.py
├── explain.py
├── streamlit_app.py
├── requirements.txt
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_pipeline.pkl
│   ├── feature_columns.pkl
│   └── shap_explainer.pkl
│
├── outputs/
│   ├── metrics.json
│   ├── model_info.json
│   ├── model_comparison.csv
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   └── shap_summary.png
│
└── README.md
```

---

# 🔄 Workflow

```
Customer Dataset
        │
        ▼
Data Cleaning
        │
        ▼
Feature Engineering
        │
        ▼
Train ML Models
        │
        ▼
Evaluate Models
        │
        ▼
Select Best Model
        │
        ▼
Save Pipeline
        │
        ▼
FastAPI Prediction API
        │
        ▼
Streamlit Dashboard
        │
        ▼
Explain Predictions using SHAP
```

---

# 🤖 Machine Learning Models

The following algorithms are trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

The best-performing model is automatically selected based on evaluation metrics.

---

# 📈 Evaluation Metrics

The models are compared using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

Outputs are stored in:

```
outputs/model_comparison.csv
outputs/metrics.json
outputs/model_info.json
```

---

# 📊 Explainable AI

The project uses **SHAP (SHapley Additive Explanations)** to explain predictions by highlighting the most influential features.

Example:

```
Prediction:
Customer Will Churn

Probability:
92%

Top Reasons:

• High Monthly Charges
• Month-to-month Contract
• Short Tenure
```

---

# ⚡ API Endpoints

## Home

```
GET /
```

Returns API status.

---

## Health Check

```
GET /health
```

Returns server health status.

---

## Model Information

```
GET /model-info
```

Returns the selected best model and accuracy.

---

## Metrics

```
GET /metrics
```

Returns evaluation metrics of all trained models.

---

## Train Model

```
POST /train
```

Retrains all ML models and saves the best-performing pipeline.

---

## Predict Customer Churn

```
POST /predict
```

Example Request

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 5,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 95.5,
  "TotalCharges": 477.5
}
```

Example Response

```json
{
  "prediction": 1,
  "label": "Customer Will Churn",
  "probability": 0.92,
  "top_reasons": [
    "High Monthly Charges",
    "Month-to-month Contract",
    "Short Tenure"
  ]
}
```

---

# ▶️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/customer-churn-prediction-platform.git
```

Move to the project folder

```bash
cd customer-churn-prediction-platform
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the virtual environment

Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Train the Model

```bash
python train.py
```

---

# ▶️ Run FastAPI

```bash
python -m uvicorn app:app --reload
```

Swagger UI

```
http://127.0.0.1:8000/docs
```

---

# ▶️ Run Streamlit

```bash
python -m streamlit run streamlit_app.py
```

Open

```
http://localhost:8501
```

---

# 📷 Output

The project generates:

- Trained ML pipeline
- Model comparison report
- Feature importance chart
- ROC Curve
- Confusion Matrix
- SHAP Summary Plot

---

# 📌 Future Enhancements

- Batch prediction using CSV upload
- Docker deployment
- Cloud deployment
- Authentication
- Interactive dashboards
- Database integration
- Model monitoring
- CI/CD pipeline

---

# 👩‍💻 Author

**Pradnya Ingle**

B.Tech Information Technology

Passionate about Machine Learning, Generative AI, LLMs, FastAPI, and MLOps.

---

# ⭐ If you found this project useful, don't forget to star the repository!