from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Canopy AI API", description="Tree planting recommendation API", version="1.0")

# Load models
clf = joblib.load('models/species_model.pkl')
reg = joblib.load('models/density_model.pkl')
le_soil = joblib.load('models/soil_encoder.pkl')

class AreaRequest(BaseModel):
    soil_type: str
    rainfall_mm: float
    temp_c: float
    slope_deg: float
    current_cover_pct: float

@app.post("/recommend")
def recommend(area: AreaRequest):
    soil_enc = le_soil.transform([area.soil_type])[0]
    features = np.array([[soil_enc, area.rainfall_mm, area.temp_c,
                          area.slope_deg, area.current_cover_pct]])
    species = clf.predict(features)[0]
    density = int(reg.predict(features)[0])
    return {"species": species, "trees_per_hectare": density}

@app.get("/")
def root():
    return {"message": "Canopy AI API is running. Use POST /recommend"}
