import os
import urllib.request
import zipfile
import geopandas as gpd

# Download Kenya counties shapefile from a public source
url = "https://data.humdata.org/dataset/a71b7b8a-7876-48bf-80b1-4c9edf64275e/resource/8bdd4604-22c9-4cac-9b29-126b3c5446a8/download/ken_adm_iebc_20191107_shp.zip"
zip_path = "data/raw/kenya_counties.zip"
extract_dir = "data/raw/kenya_counties"

if not os.path.exists(zip_path):
    print("Downloading Kenya counties shapefile...")
    urllib.request.urlretrieve(url, zip_path)
    print("Download complete.")

if not os.path.exists(extract_dir):
    print("Extracting shapefile...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print("Extraction complete.")

# Load shapefile
shp_path = os.path.join(extract_dir, "ken_adm_iebc_20191107_shp", "County.shp")
if os.path.exists(shp_path):
    gdf = gpd.read_file(shp_path)
    print(f"Loaded {len(gdf)} counties")
    print(gdf.head())
else:
    print("Shapefile not found. Check extraction path.")
    # Fallback: use a sample GeoJSON from memory
    from shapely.geometry import Point
    data = {'name': ['Embu', 'Nairobi', 'Mombasa'], 'geometry': [Point(37.45, -0.535), Point(36.82, -1.292), Point(39.66, -4.043)]}
    gdf = gpd.GeoDataFrame(data, crs="EPSG:4326")
    gdf.to_file("data/processed/sample_counties.geojson", driver="GeoJSON")
    print("Created sample counties geojson as fallback")
