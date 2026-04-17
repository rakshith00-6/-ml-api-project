from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os
import logging

# -----------------------------
# Logging setup
# -----------------------------
logging.basicConfig(level=logging.INFO)

# -----------------------------
# Initialize FastAPI app
# -----------------------------
app = FastAPI()

# -----------------------------
# Load model safely
# -----------------------------
MODEL_PATH = "model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("model.pkl not found. Ensure it is in the project directory.")

model = joblib.load(MODEL_PATH)
logging.info("Model loaded successfully")

# -----------------------------
# Input schema
# -----------------------------
class HouseInput(BaseModel):
    area: float
    bedrooms: int

# -----------------------------
# Routes
# -----------------------------
@app.get("/")
def home():
    return {"message": "ML API is running"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: HouseInput):
    try:
        prediction = model.predict([[data.area, data.bedrooms]])
        return {
            "input": {
                "area": data.area,
                "bedrooms": data.bedrooms
            },
            "predicted_price": prediction.tolist()
        }
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return {"error": str(e)}