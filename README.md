# Canopy AI – Conservative Forest Planting Recommender

Canopy AI is a **data‑driven recommendation system** that suggests optimal tree species and planting density for forest restoration projects.  
It uses **Random Forest** machine learning models, geospatial analysis (tree cover rasters), and an interactive **Streamlit** dashboard.

---

## Features

- **AI predictions** – species classifier and density regressor trained on ecological parameters (soil, rainfall, temperature, slope, current tree cover).
- **Interactive map** – select a county (Embu, Nairobi, Mombasa, etc.) and visualise its location.
- **Automatic tree cover extraction** – from GeoTIFF rasters (sample provided).
- **Reforestation suitability analysis** – identifies areas with low tree cover (<20%), calculates hectares needed to reach target.
- **REST API** – FastAPI endpoint for programmatic recommendations.
- **Pilot evaluation** – comparative simulation vs. traditional planting methods (planned).

---

## Tech Stack

| Component       | Tools |
|----------------|-------|
| ML models       | scikit‑learn (Random Forest) |
| Dashboard       | Streamlit, Folium, streamlit‑folium |
| Geospatial      | GeoPandas, Rasterio, Shapely |
| API             | FastAPI, Uvicorn |
| Data handling   | Pandas, NumPy |
| Visualisation   | Matplotlib |

---

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Topa001/canopy-ai-recommendation-system.git
   cd canopy-ai-recommendation-system
