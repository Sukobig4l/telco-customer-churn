# Telco Customer Churn Prediction

A machine learning project that predicts customer churn in a telecom company based on service usage and demographic features.

## 🔍 Project Overview
- Built using **Python**, **scikit-learn**, and **FastAPI**
- Predicts whether a customer will churn or stay
- Includes a **REST API** and a **React UI** for user interaction

## 📁 Project Structure
telco-customer-churn/
│
├── notebooks/ - Jupyter notebook for ML training
├── api/ - FastAPI backend
├── frontend/ - React-based UI
├── model/ - Saved model & encoders
├── data/ - Training dataset
└── requirements.txt

## 📊 Dataset
- Source: Kaggle Telco Customer Churn dataset
- Key features: gender, tenure, contract type, monthly charges, service usage, and more
- Target: Churn (Yes/No)

## 🧠 Models
- HistGradient Boost
- Random Forest
- XGBoost


## 🚀 How to Run
1. Clone the repo:
   ```bash
   git clone https://github.com/Sukobig4l/telco-customer-churn.git


2. Navigate to the backend folder and install dependencies:
pip install -r ../requirements.txt

3. Run the FastAPI server:
cd api
uvicorn main:app --reload

