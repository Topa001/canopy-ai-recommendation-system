import os
import pandas as pd
from pygbif import occurrences as occ

def fetch_biodiversity_data(bbox: list, output_path: str):
    """
    Fetches biodiversity occurrence data from GBIF for a given bounding box.
    bbox: [min_lon, min_lat, max_lon, max_lat]
    """
    print(f"Fetching biodiversity data for bbox: {bbox}...")
    
    # GBIF uses decimalLatitude and decimalLongitude
    # bbox format: [min_lon, min_lat, max_lon, max_lat]
    res = occ.search(
        decimalLatitude=f"{bbox[1]},{bbox[3]}",
        decimalLongitude=f"{bbox[0]},{bbox[2]}",
        limit=500
    )
    
    if 'results' not in res or not res['results']:
        print("No biodiversity data found.")
        return

    data = []
    for record in res['results']:
        data.append({
            'species': record.get('species'),
            'genus': record.get('genus'),
            'family': record.get('family'),
            'lat': record.get('decimalLatitude'),
            'lon': record.get('decimalLongitude'),
            'eventDate': record.get('eventDate')
        })
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Biodiversity data saved to {output_path}")

if __name__ == "__main__":
    output_dir = "data/raw/biodiversity"
    os.makedirs(output_dir, exist_ok=True)
    
    # Embu region bounding box
    embu_bbox = [37.3, -0.6, 37.6, -0.3]
    output_file = os.path.join(output_dir, "embu_biodiversity.csv")
    
    fetch_biodiversity_data(embu_bbox, output_file)
