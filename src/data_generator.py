import pandas as pd
import numpy as np

np.random.seed(42)
n_samples = 2000

soil_types = ['Loam', 'Clay', 'Sandy', 'Peat']
species_map = {
    'Loam': ['Olea europaea', 'Prunus africana'],
    'Clay': ['Acacia mearnsii', 'Eucalyptus grandis'],
    'Sandy': ['Casuarina equisetifolia', 'Prosopis juliflora'],
    'Peat': ['Syzygium cordatum', 'Podocarpus falcatus']
}

data = []
for _ in range(n_samples):
    soil = np.random.choice(soil_types)
    rainfall = np.random.randint(600, 2500)
    temp = np.random.uniform(12, 30)
    slope = np.random.uniform(0, 30)
    current_cover = np.random.uniform(5, 60)
    
    base_density = 300 + (rainfall - 600) / 10
    if soil == 'Loam':
        base_density *= 1.2
    elif soil == 'Clay':
        base_density *= 0.9
    density = int(np.clip(base_density + np.random.normal(0, 50), 100, 800))
    
    species = np.random.choice(species_map[soil])
    
    survival = 90 - abs(current_cover - (density/10)) * 0.5 + np.random.normal(0, 5)
    survival = np.clip(survival, 40, 98)
    
    data.append([soil, rainfall, temp, slope, current_cover, species, density, survival])

df = pd.DataFrame(data, columns=['soil_type', 'rainfall_mm', 'temp_c', 'slope_deg',
                                 'current_cover_pct', 'species', 'trees_per_ha', 'survival_rate_pct'])

df.to_csv('data/processed/training_data.csv', index=False)
print("Synthetic training data saved to data/processed/training_data.csv")
