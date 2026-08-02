# Customer Churn Prediction System

## Overview

This project is an end-to-end machine learning application that predicts whether a telecom customer is likely to churn based on demographic information, account details, and subscribed services. The solution includes data preprocessing, exploratory data analysis (EDA), machine learning model development, and deployment using Streamlit.

---

## Features

- Exploratory Data Analysis (EDA)
- Data preprocessing using Scikit-learn Pipelines
- Machine Learning model for churn prediction
- Interactive Streamlit web application
- Real-time churn prediction with probability scores

---

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

---

## Project Structure

```
Customer_Churn_Project/
│
├── app.py
├── churn_model.pkl
├── Customer_Churn_Analysis.ipynb
├── Telco-Customer-Churn.csv
├── requirements.txt
├── preprocessor.joblib
├── rf_pipeline.joblib
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/customer-churn-prediction.git
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## Model

The final deployed model is a **Logistic Regression Pipeline** built using Scikit-learn. The pipeline performs preprocessing and prediction in a single workflow, ensuring consistency between training and deployment.

---

## Future Improvements

- Deploy on Streamlit Community Cloud
- Add SHAP-based model explainability
- Improve UI and visualization
- Connect with a real-time database

---

## Author

Soumya Patil