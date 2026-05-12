import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score

# Load data
df = pd.read_csv('data/processed/training_data.csv')

# Encode soil type
le_soil = LabelEncoder()
df['soil_encoded'] = le_soil.fit_transform(df['soil_type'])

features = ['soil_encoded', 'rainfall_mm', 'temp_c', 'slope_deg', 'current_cover_pct']
X = df[features]

# Species classifier
y_species = df['species']
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X, y_species)

# Density regressor
y_density = df['trees_per_ha']
reg = RandomForestRegressor(n_estimators=100, random_state=42)
reg.fit(X, y_density)

# Evaluate
X_train, X_test, y_species_train, y_species_test = train_test_split(X, y_species, test_size=0.2, random_state=42)
clf_acc = accuracy_score(y_species_test, clf.predict(X_test))
print(f"Species classifier accuracy: {clf_acc:.2f}")

X_train, X_test, y_density_train, y_density_test = train_test_split(X, y_density, test_size=0.2, random_state=42)
reg_r2 = r2_score(y_density_test, reg.predict(X_test))
print(f"Density regressor R2 score: {reg_r2:.2f}")

# Save models and encoder
joblib.dump(clf, 'models/species_model.pkl')
joblib.dump(reg, 'models/density_model.pkl')
joblib.dump(le_soil, 'models/soil_encoder.pkl')

print("Models and encoder saved in models/")
