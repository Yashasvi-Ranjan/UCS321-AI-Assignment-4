import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("dataset.csv")

X = data[["size"]]
y = data["price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Print score
print("Model Accuracy:", model.score(X, y))