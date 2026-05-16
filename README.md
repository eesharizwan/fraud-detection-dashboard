# Fraud Detection Dashboard

Live Demo: fraud-detection-dashboard-htz3ddhyrgpxfxsixfv3ix.streamlit.app/

## Overview
This project is an AI-powered fraud and anomaly detection dashboard designed to analyze ERP transaction and retail sales data for suspicious purchasing behavior, pricing irregularities, vendor concentration risks, and anomalous transaction patterns.

The system combines machine learning, statistical anomaly detection, and explainable AI techniques to help identify potentially fraudulent or high-risk operational activity through an interactive analytics dashboard.

## Features
- Hybrid fraud detection pipeline using XGBoost, Isolation Forests, and LSTM Autoencoders
- Vendor-level and transaction-level risk analysis
- Explainable AI insights using SHAP
- Interactive Streamlit dashboard for anomaly investigation
- Retail transaction and ERP analytics workflows
- Risk scoring and temporal anomaly detection

## Technologies Used
- Python
- Streamlit
- pandas
- scikit-learn
- XGBoost
- TensorFlow / LSTM
- SHAP
- Plotly
- Power BI

## Project Structure
```text
fraud-detection-dashboard/
│
├── data/
├── models/
├── app.py
├── requirements.txt
└── README.md