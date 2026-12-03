import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Sample Data
data = {
    "Temperature": [20, 22, 25, 27, 30, 32, 35, 37, 40],
    "Revenue": [200, 220, 250, 270, 300, 320, 350, 370, 400]
}

df = pd.DataFrame(data)

# Features and Target
X = df[["Temperature"]]
y = df["Revenue"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
temp = [[33]]
prediction = model.predict(temp)

print("Predicted Revenue for 33°C:", prediction[0])

# Plot
plt.scatter(X, y, color="blue")
plt.plot(X, model.predict(X), color="red")
plt.xlabel("Temperature (°C)")
plt.ylabel("Ice Cream Revenue")
plt.title("Ice Cream Revenue Prediction")
plt.show()