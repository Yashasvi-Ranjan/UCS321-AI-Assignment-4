import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("dataset.csv")

X = data[["size"]]
y = data["price"]

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Decision Tree Model
model = DecisionTreeRegressor()
model.fit(X_scaled, y)

# Print accuracy
print("Decision Tree Accuracy:", model.score(X_scaled, y))