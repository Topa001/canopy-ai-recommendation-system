import rasterio
import geopandas as gpd
import numpy as np
from rasterio.mask import mask

def average_tree_cover(raster_path, shapefile_path, county_name):
    """
    Compute average tree cover percentage within a county boundary.
    """
    # Load shapefile
    gdf = gpd.read_file(shapefile_path)
    county = gdf[gdf['name'] == county_name]
    if county.empty:
        print(f"County '{county_name}' not found.")
        return None
    
    # Get geometry
    geom = county.geometry.values[0]
    
    # Open raster and mask
    with rasterio.open(raster_path) as src:
        out_image, out_transform = mask(src, [geom], crop=True)
        # Masked array: valid pixels only
        cover = out_image[0]
        cover_ma = np.ma.masked_equal(cover, src.nodata) if src.nodata else cover
        mean_cover = np.ma.mean(cover_ma)
    return float(mean_cover)

if __name__ == "__main__":
    raster = "data/raw/treecover/emu_treecover_sample.tif"
    shapefile = "data/processed/sample_counties.geojson"
    # For demo: compute for Embu
    cover = average_tree_cover(raster, shapefile, "Embu")
    print(f"Average tree cover for Embu: {cover:.1f}%")
