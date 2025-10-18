from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="API de Machine Learning")

# Carrega o modelo
model = joblib.load("modelo.pkl")

# Define o formato dos dados que o app vai enviar
class InputData(BaseModel):
    features: list[float]

@app.get("/")
def home():
    return {"mensagem": "API está online 🚀"}

@app.post("/predict")
def predict(data: InputData):
    # Converte lista em array numpy
    X = np.array(data.features).reshape(1, -1)
    pred = model.predict(X)[0]
    return {"prediction": int(pred)}