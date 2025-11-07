# Telco Customer Churn Prediction

A machine learning project that predicts customer churn in a telecom company based on service usage and demographic features.

## 🔍 Project Overview
- Built using **Python**, **scikit-learn**, and **FastAPI**
- Predicts whether a customer will churn or stay
- Includes a **REST API** and a **HTML, CSS, and Vanilla JavaScript**. for user interaction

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

4. Run the Vanilla JavaScript Frontend (UI)
Open the HTML File:
Keep the FastAPI server running.
Navigate to the frontend/ directory in your file explorer.
Launch in Browser:
Double-click on the main HTML file to open the user interface in your web browser. The JavaScript code will communicate with the backend running on http://127.0.0.1:8000.
