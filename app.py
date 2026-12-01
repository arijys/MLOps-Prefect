
from fastapi import FastAPI, HTTPException
from model_pipeline import load_model, predict
from pathlib import Path

app = FastAPI(title="Adult ML API")

MODEL_PATH = Path(__file__).parent / "models" / "adult_model.pkl"

model = load_model(MODEL_PATH)


@app.get("/")
def home():
    return {"message": "API Machine Learning operationnelle"}


@app.post("/predict")
def predict_result(features: dict):
    try:
        prediction = predict(model, features)

        return {"prediction": str(prediction)}

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
