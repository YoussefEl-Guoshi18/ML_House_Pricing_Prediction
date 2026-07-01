
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

project_folder = Path(__file__).resolve().parent.parent
train_file = project_folder / "data" / "train.csv"

data = pd.read_csv(train_file)

# Choose the columns that the model will use to predict the house price.
features = ["GrLivArea", "OverallQual", "GarageCars", "TotalBsmtSF", "YearBuilt", "FullBath"]

# Remove rows that are missing any of the input features or the label.
data = data.dropna(subset=features + ["SalePrice"])

# Fetch the input features and label from the CSV and convert them to arrays.
X = data[features].values
Y = data["SalePrice"].values

# Calculate the average value for each input feature.
X_mean = X.mean(axis=0)

# Calculate the standard deviation for each input feature.
X_std = X.std(axis=0)

y_mean = Y.mean()
y_std = Y.std()

# Helps convert large numbers to smaller numbers to help gradient descent run smoother and faster
X_scaled = (X - X_mean) / X_std
Y_scaled = (Y - y_mean) / y_std

# Create one weight for each input feature.
w = np.zeros(X_scaled.shape[1])

# Setting bias to zero
b = 0

# Controls how big each step is. Too big each step will overshoot the minimum, too small and it will take forever to converge
learning_rate = 0.01 # At 0.01, it converges at 417 interations. Decreasing to 0.001 lead to the same value but had over 3000 iterations. 

# This sets the number of times for the model to update w and b.
max_iterations = 100000

# This controls when the training will stop.
tolerance = 0.000000001

# Set to infinity because before the training starts, we don't have any previous loss value yet.
previous_loss = float("inf")

# Counting the row of training data we have.
n = len(X_scaled)

# Repeats max_iterations times unless the model converges earlier.
for iteration in range(max_iterations):
    y_pred = X_scaled @ w + b

    # Calculate the error between the predicted and actual values. Positive error meaning the predicted value is higher than the actual value, and negative error meaning the predicted value is lower than the actual value.
    error = y_pred - Y_scaled

    # It squares every error then finds the average.
    loss = (error ** 2).mean()

    # This calculates the gradient of the loss function with respect to w and b. The gradient tells us how to change w and b to reduce the loss. Using transpose of X_scaled so Python can calculate the gradient for each features rather than the house.
    dw = (2 / n) * (X_scaled.T @ error)
    db = (2 / n) * error.sum()

    # It helps change the values of w and b to reduce the loss. It moves w and b in the opposite direction of the gradient.
    w = w - learning_rate * dw
    b = b - learning_rate * db

    if iteration % 100 == 0:
        # Helps to monitor the training process by printing the current iteration and loss value every 1000 iterations, to see how its improving.
        print(f"Iteration {iteration}: Loss = {loss}")
        print(f"w: {w}, b: {b} \n")

        # If the loss is larger than the pervious loss, it means the model is diverging instead of converging.
    if abs(previous_loss - loss) < tolerance: 
        print(f"Converged after {iteration} iterations.")
        break
    
    previous_loss = loss

# Makes the final predictions.
final_predictions_scaled = X_scaled @ w + b

# Converts the scaled predictions back to the original scale of house prices.
final_predictions = (final_predictions_scaled * y_std) + y_mean

print("Final w:", w)
print("Final b:", b)
print("Final Loss:", loss)
print(f"Average error in price: {abs(final_predictions - Y).mean():.2f}")

# Creates a scatter plot comparing real prices against predicted prices.
plt.scatter(Y, final_predictions, color='blue', label='Predicted Prices')

# Draws a perfect prediction line for comparison.
lowest_price = min(Y.min(), final_predictions.min())
highest_price = max(Y.max(), final_predictions.max())
plt.plot([lowest_price, highest_price], [lowest_price, highest_price], color='red', label='Perfect Prediction')

# Labeling the x and y axes.
plt.xlabel('Real House Price')
plt.ylabel('Predicted House Price')

plt.title('Real Prices vs Predicted Prices')
plt.legend()
plt.show()
