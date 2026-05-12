import os
import pystac_client
import planetary_computer
import odc.stac
import xarray as xr
import rioxarray
import numpy as np
from typing import List, Dict

class DynamicDataFetcher:
    def __init__(self):
        self.catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=planetary_computer.sign_inplace,
        )

    def fetch_all_layers(self, bbox: List[float], resolution: float = 0.001) -> xr.Dataset:
        """
        Fetches Tree Cover, Climate, and Topography for a given bbox.
        resolution: degrees (0.001 ~ 111m)
        """
        print(f"Fetching all layers for bbox: {bbox} at res: {resolution}")
        
        layers = {}

        # 1. ESA WorldCover
        search_wc = self.catalog.search(collections=["esa-worldcover"], bbox=bbox, datetime="2021-01-01/2021-12-31")
        items_wc = search_wc.item_collection()
        print(f"ESA WorldCover: Found {len(items_wc)} items")
        if items_wc:
            ds_wc = odc.stac.load(items_wc, crs="EPSG:4326", resolution=resolution, bbox=bbox)
            if "map" in ds_wc:
                layers["tree_cover"] = (ds_wc["map"] == 10).astype(float).isel(time=0)

        # 2. TerraClimate
        search_tc = self.catalog.search(collections=["terraclimate"], bbox=bbox, datetime="2022-01-01/2022-01-31")
        items_tc = search_tc.item_collection()
        print(f"TerraClimate: Found {len(items_tc)} items")
        if items_tc:
            ds_tc = odc.stac.load(items_tc, crs="EPSG:4326", resolution=resolution, bbox=bbox)
            print(f"TerraClimate bands: {list(ds_tc.data_vars)}")
            if "ppt" in ds_tc:
                layers["rainfall"] = ds_tc["ppt"].mean(dim="time")
            if "tmax" in ds_tc:
                layers["temp_max"] = ds_tc["tmax"].mean(dim="time")

        # 3. NASADEM
        search_dem = self.catalog.search(collections=["nasadem"], bbox=bbox)
        items_dem = search_dem.item_collection()
        print(f"NASADEM: Found {len(items_dem)} items")
        if items_dem:
            ds_dem = odc.stac.load(items_dem, crs="EPSG:4326", resolution=resolution, bbox=bbox)
            print(f"NASADEM bands: {list(ds_dem.data_vars)}")
            if "elevation" in ds_dem:
                elevation = ds_dem["elevation"].isel(time=0)
                # Calculate slope (rough approximation in degrees)
                # In a real app we'd use richdem or similar, but let's do a simple gradient
                # 1 degree lat/lon is ~111km
                dy, dx = np.gradient(elevation.values)
                slope = np.sqrt(dx**2 + dy**2) / (resolution * 111000) # rise over run
                slope_deg = np.arctan(slope) * 180 / np.pi
                layers["slope"] = xr.DataArray(slope_deg, coords=elevation.coords, dims=elevation.dims)

        # Merge all into one dataset
        if not layers:
            raise ValueError("No data layers found for this area.")

        # Ensure all layers have same spatial coords and drop time conflicts
        base_layer = list(layers.values())[0]
        aligned_layers = {}
        for name, layer in layers.items():
            # Drop time dimension/coord to allow merging of layers from different times
            layer = layer.drop_vars("time", errors="ignore")
            aligned_layers[name] = layer.rio.reproject_match(base_layer)
        
        return xr.Dataset(aligned_layers)

if __name__ == "__main__":
    fetcher = DynamicDataFetcher()
    embu_bbox = [37.3, -0.6, 37.6, -0.3]
    try:
        ds = fetcher.fetch_all_layers(embu_bbox)
        print("Successfully fetched layers:")
        print(ds)
        ds.to_netcdf("data/processed/embu_dynamic_layers.nc")
    except Exception as e:
        print(f"Error: {e}")
