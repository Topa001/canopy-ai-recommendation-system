import os
import pystac_client
import planetary_computer
import odc.stac
import xarray as xr
import rioxarray
from typing import List

def download_esa_worldcover(bbox: List[float], output_path: str):
    """
    Downloads ESA WorldCover 10m data for a given bounding box.
    bbox: [min_lon, min_lat, max_lon, max_lat]
    """
    print(f"Searching for ESA WorldCover data for bbox: {bbox}...")
    
    # Open the Planetary Computer STAC catalog
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    # Search for ESA WorldCover 2021
    search = catalog.search(
        collections=["esa-worldcover"],
        bbox=bbox,
        datetime="2021-01-01/2021-12-31"
    )

    items = search.item_collection()
    if not items:
        print("No items found for the given bounding box.")
        return

    print(f"Found {len(items)} items. Loading data...")

    # Load data directly into an xarray dataset
    ds = odc.stac.load(
        items,
        crs="EPSG:4326",
        resolution=0.0001,  # ~11m resolution
        bbox=bbox,
        chunks={"x": 512, "y": 512}
    )

    # Extract the map band (land cover classes)
    # ESA WorldCover class 10 is "Tree cover"
    # We'll create a mask where 1 = tree cover, 0 = other
    tree_cover_mask = (ds["map"] == 10).astype("uint8")

    # Save to GeoTIFF
    print(f"Saving tree cover mask to {output_path}...")
    # Select first time slice if multiple exist
    if "time" in tree_cover_mask.dims:
        tree_cover_mask = tree_cover_mask.isel(time=0)
        
    tree_cover_mask.rio.to_raster(output_path)
    print("Download and processing complete.")

if __name__ == "__main__":
    output_dir = "data/raw/treecover"
    os.makedirs(output_dir, exist_ok=True)
    
    # Embu region bounding box
    embu_bbox = [37.3, -0.6, 37.6, -0.3]
    output_file = os.path.join(output_dir, "embu_treecover_10m.tif")
    
    download_esa_worldcover(embu_bbox, output_file)
