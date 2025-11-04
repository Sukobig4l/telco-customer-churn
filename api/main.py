from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import uvicorn
import pandas as pd



from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or specify your frontend URL later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



class ModelInput(BaseModel):

    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

# Loading label encoders 
try:
    with open('../model/encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)
    print(f"Successfully loaded {len(label_encoders)} label encoders.")
except FileNotFoundError:
    print("Label encoders file not found!")
    label_encoders = {}
except Exception as e:
    print(f"Error loading label encoder file: {e}")
    label_encoders = {}

# Loading  saved model
try:
    with open('../model/customer_churn_model.pkl', 'rb') as f:
        model_data = pickle.load(f)

    model = model_data["model"]
    model_features = model_data["features_names"]

    if not model or not model_features:
        raise Exception("Model file is corrupt or missing 'model'/'features_names' keys.")
        
    print(f"Successfully loaded model and {len(model_features)} feature names.")


except FileNotFoundError:
    print("Model file not found!")
except Exception as e:
    print(f"Error loading model: {e}")


@app.get("/")
def read_root():
    """Endpoint to check if the api is running"""
    return {"message": "Customer Churn Prediction API is running..."}

@app.post("/predict")
def predict_churn(input_data: ModelInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Cannot make prediction.")
    if model_features is None:
        raise HTTPException(status_code=503, detail="Model feature list is not loaded. Cannot make predictions.")
    if not label_encoders:
        raise HTTPException(status_code=503, detail="Label encoders are not loaded. Cannot process data")
    
    try:
        data = input_data.model_dump()
        df = pd.DataFrame([data])

        for col, encoder in label_encoders.items():
            if col in df.columns:
                try:
                    df[col] = encoder.transform(df[col])
                except ValueError as e:
                    print(f"Error encoding '{col}': {e}")
                    raise HTTPException(status_code=400,detail=f"Invalid value for '{col}': '{df[col].iloc[0]}'. "
                               f"This value was not seen during training.")
                
            else:
                print(f"Warning: Column '{col}' from encoder file not in input data.")
        try:
            features = df[model_features]
        except KeyError as e:
            missing_cols = set(model_features) - set(df.columns)
            raise HTTPException(status_code=400, 
                detail=f"Input data is missing expected columns: {missing_cols}. Error: {e}")


        prediction = model.predict(features)
        prediction_proba = model.predict_proba(features)

        prediction_label = "Churn" if int(prediction[0]) == 1 else "No Churn"
        probability_churn = float(prediction_proba[0][1])

        return {
            "prediction": prediction_label,
            "prediction_raw": int(prediction[0]),
            "probability_churn": probability_churn,
            "probability_no_churn": 1.0 - probability_churn
        }

    except HTTPException as e:
        raise e
    except Exception as e:
        print(f"An error occurred during prediction: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {str(e)}")


if __name__ == "__main__":
    print(f"Starting API server on http://127.0.0.1:8000")
    print("Available endpoints:")
    print("  GET /")
    print("  POST /predict")
    uvicorn.run(app, host="127.0.0.1", port=8000)
