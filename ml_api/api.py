import torch
import torch.nn as nn
from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel

# === Load Scaler & Model ===
scaler = joblib.load("models/scaler.pkl")

class WaterQualityNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.model(x)

# Load model
model = WaterQualityNN(input_dim=17)
model.load_state_dict(torch.load("models/model.pth"))
model.eval()

# === FastAPI Setup ===
app = FastAPI(title="Water Quality Prediction API")

# === Pydantic Models ===
class SensorData(BaseModel):
    sweet: float
    sour: float
    salty: float
    bitter: float
    pungent: float
    astringent: float
    pH: float
    tds: float
    temperature: float
    alkaloids: float
    flavonoids: float
    tannins: float
    nir_1: float
    nir_2: float
    nir_3: float
    nir_4: float
    nir_5: float

class WaterSample(BaseModel):
    device_id: str
    timestamp: str
    sensors: SensorData

# === API Endpoint ===
@app.post("/predict")
def predict(sample: WaterSample):
    s = sample.sensors

    # Convert to numpy array for model
    data = np.array([[s.sweet, s.sour, s.salty, s.bitter,
                      s.pungent, s.astringent, s.pH, s.tds,
                      s.temperature, s.alkaloids, s.flavonoids,
                      s.tannins, s.nir_1, s.nir_2, s.nir_3,
                      s.nir_4, s.nir_5]])

    # Scale and convert to tensor
    data_scaled = scaler.transform(data)
    data_tensor = torch.tensor(data_scaled, dtype=torch.float32)

    # Predict quality score
    with torch.no_grad():
        output = model(data_tensor)
        prob = torch.sigmoid(output).item()
        quality_score = round(prob * 100, 2)

    # Adulteration rules
    adulteration_detected = False
    if s.pH < 5.0 or s.tds > 900 or s.sweet > 0.5:
        adulteration_detected = True

    return {"quality_score": quality_score, "adulteration_detected": adulteration_detected}
