import os
import xarray as xr
import rioxarray
import numpy as np

def calculate_suitability_multi(ds: xr.Dataset) -> xr.DataArray:
    """
    Calculates reforestation suitability based on multiple layers:
    - tree_cover: areas where cover is 0 are preferred
    - rainfall: areas with > 800mm are preferred
    - slope: areas with moderate slope (to prevent erosion) are preferred
    """
    print("Calculating multi-layer suitability...")
    
    # 1. Cover Factor (Low cover = High suitability)
    # ds["tree_cover"] is 1 for tree, 0 for other. So 1 - tree_cover is our gap.
    cover_suit = 1.0 - ds["tree_cover"]
    
    # 2. Rainfall Factor (Score increases with rainfall up to a point)
    # Normalized between 600 and 1500 mm
    rainfall_suit = ((ds["rainfall"] - 600) / (1500 - 600)).clip(0, 1)
    
    # 3. Slope Factor (Prefer slopes between 2 and 15 degrees)
    slope_suit = xr.where((ds["slope"] > 2) & (ds["slope"] < 15), 1.0, 0.5)
    
    # Weighted Score
    # 50% Cover Gap, 30% Rainfall, 20% Slope
    total_score = (0.5 * cover_suit) + (0.3 * rainfall_suit) + (0.2 * slope_suit)
    
    return total_score

if __name__ == "__main__":
    # Test with the dynamic layers if they exist
    layers_path = "data/processed/embu_dynamic_layers.nc"
    output_dir = "data/processed/suitability"
    os.makedirs(output_dir, exist_ok=True)
    
    if os.path.exists(layers_path):
        ds = xr.open_dataset(layers_path)
        score = calculate_suitability_multi(ds)
        output_file = os.path.join(output_dir, "embu_dynamic_suitability.tif")
        score.rio.to_raster(output_file)
        print(f"Dynamic suitability map created at {output_file}")
    else:
        print("No dynamic layers found. Run dynamic_data_fetcher.py first.")
