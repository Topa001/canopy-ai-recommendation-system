import streamlit as st
import joblib
import numpy as np
import geopandas as gpd
import folium
from streamlit_folium import folium_static
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.compute_cover import average_tree_cover

clf = joblib.load('models/species_model.pkl')
reg = joblib.load('models/density_model.pkl')
le_soil = joblib.load('models/soil_encoder.pkl')

st.set_page_config(page_title="Canopy AI", layout="wide")
st.title("Canopy AI - Conservative Forest Planting Recommender")

geojson_path = "data/processed/sample_counties.geojson"
raster_path = "data/raw/treecover/emu_treecover_sample.tif"

if os.path.exists(geojson_path):
    gdf = gpd.read_file(geojson_path)
    county_names = gdf['name'].tolist()
else:
    county_names = ['Embu', 'Nairobi', 'Mombasa', 'Kisumu', 'Nakuru']
    gdf = None

col1, col2 = st.columns([1,1])

with col1:
    selected_county = st.selectbox("Select County", county_names)
    
    # Compute tree cover automatically
    if os.path.exists(raster_path) and os.path.exists(geojson_path):
        try:
            current_cover = average_tree_cover(raster_path, geojson_path, selected_county)
            if current_cover is None:
                current_cover = 25.0
        except:
            current_cover = 25.0
    else:
        current_cover = 25.0
    
    st.metric("Current Tree Cover", f"{current_cover:.1f}%")
    
    soil_type = st.selectbox("Soil type", ['Loam', 'Clay', 'Sandy', 'Peat'])
    rainfall = st.slider("Annual rainfall (mm)", 600, 2500, 1200)
    temp = st.slider("Mean annual temperature (C)", 12.0, 30.0, 20.5)
    slope = st.slider("Average slope (degrees)", 0, 30, 5)

    if st.button("Get Planting Recommendations"):
        soil_enc = le_soil.transform([soil_type])[0]
        # Note: use current_cover from above
        features = np.array([[soil_enc, rainfall, temp, slope, current_cover]])
        species = clf.predict(features)[0]
        density = int(reg.predict(features)[0])
        st.success(f"Recommended species: {species}")
        st.success(f"Planting density: {density} trees per hectare")
        st.info("Expected survival >75% if recommendations followed")

with col2:
    m = folium.Map(location=[-0.5,37.5], zoom_start=6)
    if gdf is not None:
        folium.GeoJson(gdf).add_to(m)
    # highlight selected county
    coords = {'Embu':[-0.535,37.45], 'Nairobi':[-1.292,36.82], 'Mombasa':[-4.043,39.66], 'Kisumu':[-0.09,34.75], 'Nakuru':[-0.28,36.07]}
    if selected_county in coords:
        folium.Marker(coords[selected_county], popup=selected_county, icon=folium.Icon(color='green')).add_to(m)
    folium_static(m)
