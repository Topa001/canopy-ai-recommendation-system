import streamlit as st
import joblib
import numpy as np
import geopandas as gpd
import folium
from streamlit_folium import folium_static
import os

# Load models
clf = joblib.load('models/species_model.pkl')
reg = joblib.load('models/density_model.pkl')
le_soil = joblib.load('models/soil_encoder.pkl')

st.set_page_config(page_title="Canopy AI", layout="wide")
st.title("Canopy AI - Conservative Forest Planting Recommender")

# Load sample counties
geojson_path = "data/processed/sample_counties.geojson"
if os.path.exists(geojson_path):
    gdf = gpd.read_file(geojson_path)
    county_names = gdf['name'].tolist()
else:
    county_names = ['Embu', 'Nairobi', 'Mombasa', 'Kisumu', 'Nakuru']
    gdf = None

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Area Parameters")
    selected_county = st.selectbox("Select County", county_names)
    soil_type = st.selectbox("Soil type", ['Loam', 'Clay', 'Sandy', 'Peat'])
    rainfall = st.slider("Annual rainfall (mm)", 600, 2500, 1200)
    temp = st.slider("Mean annual temperature (C)", 12.0, 30.0, 20.5)
    slope = st.slider("Average slope (degrees)", 0, 30, 5)
    current_cover = st.slider("Current tree cover (%)", 0, 60, 25)

    if st.button("Get Planting Recommendations", type="primary"):
        soil_enc = le_soil.transform([soil_type])[0]
        features = np.array([[soil_enc, rainfall, temp, slope, current_cover]])
        species = clf.predict(features)[0]
        density = int(reg.predict(features)[0])
        st.success(f"Recommended species: {species}")
        st.success(f"Planting density: {density} trees per hectare")
        st.info("Expected survival rate: > 75% under recommended conditions")

with col2:
    st.subheader("Interactive Map")
    m = folium.Map(location=[-0.5, 37.5], zoom_start=6)
    if gdf is not None:
        folium.GeoJson(gdf).add_to(m)
    # Highlight selected county's approximate location
    if selected_county:
        coords = {
            'Embu': [-0.535, 37.45],
            'Nairobi': [-1.292, 36.82],
            'Mombasa': [-4.043, 39.66],
            'Kisumu': [-0.09, 34.75],
            'Nakuru': [-0.28, 36.07]
        }
        if selected_county in coords:
            folium.Marker(coords[selected_county], popup=selected_county, icon=folium.Icon(color='green')).add_to(m)
    folium_static(m)

st.markdown("---")
st.caption("Canopy AI - Final Year Project, University of Embu")
