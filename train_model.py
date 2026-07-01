import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Dataset load
data = pd.read_csv("placement.csv")

# Input features
X = data[["CGPA", "Internships", "Projects", "CodingScore", "Communication"]]

# Output
y = data["Placement"]

# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train
model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained successfully!")