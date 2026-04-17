import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

# Features: [area, bedrooms]
X = np.array([
    [1000, 2],
    [1500, 3],
    [2000, 4],
    [2500, 4],
    [3000, 5]
])

# Prices (in lakhs)
y = np.array([30, 45, 60, 75, 90])

model = LinearRegression()
model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model trained and saved!")