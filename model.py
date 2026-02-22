import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("dataset.csv")

X = data[["size"]]
y = data["price"]

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = LinearRegression()
model.fit(X_scaled, y)

# Print score
print("Model Accuracy:", model.score(X_scaled, y))