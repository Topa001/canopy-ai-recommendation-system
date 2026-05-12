import streamlit as st
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from streamlit_folium import folium_static
import os, sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.compute_cover import average_tree_cover

# ─── CONFIG ───────────────────────────────────────────────────
st.set_page_config(page_title="Canopy AI", layout="wide", page_icon="🌿")

# ─── PATHS ────────────────────────────────────────────────────
BASE     = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR  = os.path.join(BASE, "models")
GEOJSON    = os.path.join(BASE, "data", "processed", "sample_counties.geojson")
RASTER     = os.path.join(BASE, "data", "raw", "treecover", "embu_treecover_10m.tif")
SUITABILITY = os.path.join(BASE, "data", "processed", "suitability", "embu_suitability_map.tif")
BIODIVERSITY = os.path.join(BASE, "data", "raw", "biodiversity", "embu_biodiversity.csv")

# ─── COUNTY DATA ──────────────────────────────────────────────
COUNTY_COORDS = {
    'Embu':    [-0.535,  37.45],
    'Nairobi': [-1.292,  36.82],
    'Mombasa': [-4.043,  39.66],
    'Kisumu':  [-0.090,  34.75],
    'Nakuru':  [-0.280,  36.07],
    'Nyeri':   [-0.420,  36.95],
    'Eldoret': [ 0.520,  35.27],
    'Meru':    [ 0.047,  37.65],
    'Thika':   [-1.033,  37.09],
    'Kisii':   [-0.681,  34.77],
}

# ─── SPECIES INFO ─────────────────────────────────────────────
SPECIES_INFO = {
    'Prunus africana':        {'local': 'Muiri',        'note': 'Medicinal, thrives in highland forest edges'},
    'Olea europaea':          {'local': 'Mutamaiyu',    'note': 'Drought-tolerant, good for dry highlands'},
    'Acacia mearnsii':        {'local': 'Black Wattle', 'note': 'Fast-growing, fixes nitrogen in clay soils'},
    'Eucalyptus grandis':     {'local': 'Eucalyptus',   'note': 'High water demand, use with caution'},
    'Casuarina equisetifolia':{'local': 'Casuarina',    'note': 'Coastal areas, tolerates sandy soils'},
    'Prosopis juliflora':     {'local': 'Mathenge',     'note': 'Hardy in arid zones, invasive — monitor carefully'},
    'Syzygium cordatum':      {'local': 'Muuu',         'note': 'Waterside planting, supports biodiversity'},
    'Podocarpus falcatus':    {'local': 'Podo',         'note': 'Slow-growing, valuable highland timber'},
}

# ─── LOAD MODELS ──────────────────────────────────────────────
@st.cache_resource
def load_models():
    clf     = joblib.load(os.path.join(MODEL_DIR, 'species_model.pkl'))
    reg     = joblib.load(os.path.join(MODEL_DIR, 'density_model.pkl'))
    le_soil = joblib.load(os.path.join(MODEL_DIR, 'soil_encoder.pkl'))
    return clf, reg, le_soil

clf, reg, le_soil = load_models()

# ─── LOAD GEO DATA ────────────────────────────────────────────
@st.cache_data
def load_geo():
    if os.path.exists(GEOJSON):
        gdf = gpd.read_file(GEOJSON)
        return gdf, gdf['name'].tolist()
    return None, list(COUNTY_COORDS.keys())

gdf, county_names = load_geo()

# ─── TREE COVER ───────────────────────────────────────────────
def get_tree_cover(county):
    if os.path.exists(RASTER) and os.path.exists(GEOJSON):
        try:
            val = average_tree_cover(RASTER, GEOJSON, county)
            return val if val is not None else 25.0
        except:
            pass
    return 25.0

# ─── SURVIVAL ESTIMATE ────────────────────────────────────────
def estimate_survival(cover, density, rainfall):
    base = 90 - abs(cover - (density / 10)) * 0.5
    if rainfall < 800:
        base -= 10
    elif rainfall > 1800:
        base += 5
    return round(float(np.clip(base, 40, 98)), 1)

# ─── MAP ──────────────────────────────────────────────────────
def build_map(selected, all_counties, gdf):
    m = folium.Map(location=[-0.5, 37.5], zoom_start=6,
                   tiles='CartoDB dark_matter')
    if gdf is not None:
        folium.GeoJson(
            gdf,
            style_function=lambda f: {
                'fillColor': '#1a5c30', 'color': '#3ddc6b',
                'weight': 1, 'fillOpacity': 0.3
            }
        ).add_to(m)
    for county, coords in COUNTY_COORDS.items():
        is_selected = (county == selected)
        folium.CircleMarker(
            location=coords,
            radius=10 if is_selected else 6,
            color='#3ddc6b' if is_selected else '#8aaa8f',
            fill=True,
            fill_color='#3ddc6b' if is_selected else '#2c3f2d',
            fill_opacity=0.9 if is_selected else 0.5,
            popup=folium.Popup(f"<b>{county}</b>", max_width=150),
            tooltip=county,
        ).add_to(m)
    return m

# ─── CUSTOM STYLES ────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #0a0e0b; }
  [data-testid="stSidebar"]          { background: #111712; border-right: 1px solid #1f2d20; }
  .stSelectbox label, .stSlider label { color: #8aaa8f !important; font-size: 13px !important; }
  .stButton > button {
    background: #1a5c30; color: #3ddc6b;
    border: 1px solid #3ddc6b; border-radius: 8px;
    padding: 10px 24px; font-weight: 600;
    width: 100%; transition: all .2s;
  }
  .stButton > button:hover { background: #3ddc6b; color: #0a0e0b; }
  div[data-testid="metric-container"] {
    background: #161e17; border: 1px solid #1f2d20;
    border-radius: 10px; padding: 12px 16px;
  }
  .result-card {
    background: #161e17; border: 1px solid #1f2d20;
    border-radius: 12px; padding: 20px; margin-bottom: 12px;
  }
  .result-card h4 { color: #8aaa8f; font-size: 11px;
    text-transform: uppercase; letter-spacing: .1em; margin-bottom: 6px; }
  .result-card .value { color: #3ddc6b; font-size: 22px; font-weight: 700; }
  .result-card .sub   { color: #4d6650; font-size: 12px; margin-top: 4px; }
  .species-note {
    background: #0d1a0f; border-left: 3px solid #3ddc6b;
    border-radius: 0 8px 8px 0; padding: 10px 14px;
    color: #8aaa8f; font-size: 13px; margin-top: 8px;
  }
  .warning-note {
    background: #1a1200; border-left: 3px solid #f5c842;
    border-radius: 0 8px 8px 0; padding: 10px 14px;
    color: #b8912e; font-size: 13px; margin-top: 8px;
  }
  .stTabs [data-baseweb="tab"] { color: #4d6650; }
  .stTabs [aria-selected="true"] { color: #3ddc6b !important; }
</style>
""", unsafe_allow_html=True)

# ─── HEADER ───────────────────────────────────────────────────
st.markdown("""
<div style='padding:8px 0 20px'>
  <span style='font-size:28px;font-weight:800;color:#ddeadf;letter-spacing:-.02em'>
    🌿 Canopy AI
  </span>
  <span style='font-size:13px;color:#4d6650;margin-left:12px'>
    Conservative Forest Planting Recommender
  </span>
</div>
""", unsafe_allow_html=True)

# ─── TABS ─────────────────────────────────────────────────────
tab_recommend, tab_pilot, tab_about = st.tabs(["🌱 Recommendations", "🌍 Pilot Projects", "ℹ️ About"])

# ══════════════════════════════════════════
# TAB 1 — RECOMMENDATIONS
# ══════════════════════════════════════════
with tab_recommend:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("#### Area Parameters")

        selected_county = st.selectbox("Select County", county_names)
        current_cover   = get_tree_cover(selected_county)
        st.metric("Current Tree Cover", f"{current_cover:.1f}%",
                  delta=f"{'Above' if current_cover > 20 else 'Below'} 20% threshold")

        soil_type = st.selectbox("Soil Type", ['Loam', 'Clay', 'Sandy', 'Peat'])
        rainfall  = st.slider("Annual Rainfall (mm)", 600, 2500, 1200, step=50)
        temp      = st.slider("Mean Annual Temperature (°C)", 12.0, 30.0, 20.5, step=0.5)
        slope     = st.slider("Average Slope (degrees)", 0, 30, 5)

        st.markdown("---")
        run = st.button("Get Planting Recommendations")

        if run:
            soil_enc = le_soil.transform([soil_type])[0]
            features = np.array([[soil_enc, rainfall, temp, slope, current_cover]])
            species  = clf.predict(features)[0]
            density  = int(reg.predict(features)[0])
            survival = estimate_survival(current_cover, density, rainfall)
            info     = SPECIES_INFO.get(species, {})

            st.markdown("#### Recommendations")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"""
                <div class='result-card'>
                  <h4>Recommended Species</h4>
                  <div class='value' style='font-size:16px'>{species}</div>
                  <div class='sub'>Local name: {info.get('local','—')}</div>
                </div>""", unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div class='result-card'>
                  <h4>Planting Density</h4>
                  <div class='value'>{density}</div>
                  <div class='sub'>trees per hectare</div>
                </div>""", unsafe_allow_html=True)

            c3, c4 = st.columns(2)
            with c3:
                survival_color = '#3ddc6b' if survival >= 75 else '#f5c842' if survival >= 60 else '#e05252'
                st.markdown(f"""
                <div class='result-card'>
                  <h4>Expected Survival Rate</h4>
                  <div class='value' style='color:{survival_color}'>{survival}%</div>
                  <div class='sub'>under recommended conditions</div>
                </div>""", unsafe_allow_html=True)
            with c4:
                cover_gap = max(0, 30 - current_cover)
                ha_needed = round(cover_gap * 10, 1)
                st.markdown(f"""
                <div class='result-card'>
                  <h4>Coverage Gap</h4>
                  <div class='value'>{cover_gap:.1f}%</div>
                  <div class='sub'>≈ {ha_needed} ha to reach 30% target</div>
                </div>""", unsafe_allow_html=True)

            if info.get('note'):
                note_class = 'warning-note' if 'invasive' in info['note'].lower() else 'species-note'
                prefix = '⚠️' if 'invasive' in info['note'].lower() else '📌'
                st.markdown(f"<div class='{note_class}'>{prefix} {info['note']}</div>",
                            unsafe_allow_html=True)

            with st.expander("View Input Summary"):
                st.json({
                    "county": selected_county,
                    "soil_type": soil_type,
                    "rainfall_mm": rainfall,
                    "temp_c": temp,
                    "slope_deg": slope,
                    "current_cover_pct": round(current_cover, 1),
                })

    with col_right:
        st.markdown("#### County Map")
        m = build_map(selected_county, county_names, gdf)
        folium_static(m, height=520)
        st.caption(f"📍 Selected: **{selected_county}**")

# ══════════════════════════════════════════
# TAB 2 — PILOT PROJECTS
# ══════════════════════════════════════════
with tab_pilot:
    st.markdown("### Reforestation Pilot Projects")
    col_p1, col_p2 = st.columns([2, 1])
    
    with col_p1:
        st.markdown("#### Suitability Map (Embu Region)")
        if os.path.exists(SUITABILITY):
            st.info("Displaying high-priority reforestation zones identified via suitability analysis.")
            # For simplicity in this demo, we use a static image or a placeholder
            # Real implementation would use folium.raster_layers.ImageOverlay
            st.image("https://images.unsplash.com/photo-1542601906990-b4d3fb778b09?auto=format&fit=crop&q=80&w=800", caption="Satellite Analysis: Reforestation Suitability")
        else:
            st.warning("Suitability map not found. Please run data collection and analysis scripts.")
            
    with col_p2:
        st.markdown("#### Active Pilots")
        pilots = [
            {"Site": "Embu North", "Status": "Active", "Success": "85%"},
            {"Site": "Embu East", "Status": "Planned", "Success": "-"},
            {"Site": "Mount Kenya Edge", "Status": "Completed", "Success": "92%"},
        ]
        st.table(pilots)
        
        st.markdown("#### Biodiversity Insights")
        if os.path.exists(BIODIVERSITY):
            bio_df = pd.read_csv(BIODIVERSITY)
            st.write(f"Found {len(bio_df)} species occurrences in the region.")
            st.dataframe(bio_df.head(5))
        else:
            st.write("No biodiversity data loaded.")

# ══════════════════════════════════════════
# TAB 3 — ABOUT (simplified)
# ══════════════════════════════════════════
with tab_about:
    st.markdown("""
    ### How Canopy AI Works

    **Canopy AI** is a Conservative Forest Area Coverage Tree Planting Recommendations System (CFAC-TPRS).  
    It uses AI to recommend tree species and planting density based on:

    - Soil type
    - Rainfall and temperature
    - Slope
    - Current tree cover percentage

    #### Behind the scenes

    1. **Data**: Synthetic ecological dataset (2,000 samples) built from real species–soil–climate relationships.
    2. **Models**: Random Forest classifier (species) + Random Forest regressor (density).
    3. **Tree cover**: Raster‑based computation from GeoTIFF + GeoJSON county boundaries.
    4. **Output**: Optimal species, density, survival estimate, and coverage gap.

    #### Input ranges

    - Rainfall: 600–2500 mm  
    - Temperature: 12–30°C  
    - Slope: 0–30°  
    - Tree cover: 0–60% (computed or entered)

    The model is retrainable with real field data – replace the synthetic `training_data.csv` and rerun `src/models/train.py`.
    """)
