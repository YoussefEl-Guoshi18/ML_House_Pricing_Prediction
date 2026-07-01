# House Price ML Project

## Goal

The goal of this project is to predict house prices using machine learning.

At the start, I am using one input feature:

- `GrLivArea`: the above-ground living area of the house

The label I am trying to predict is:

- `SalePrice`: the real selling price of the house

## What I Have Done

### 30-06-2026

- Set up the project folder.
- Installed the modules needed for the project:
  - pandas
  - matplotlib
  - scikit-learn
- Loaded the training data from `data/train.csv`.
- Selected `GrLivArea` as the input feature.
- Selected `SalePrice` as the label.
- Built a manual linear regression model using:

prediction = w * x + b

- Used gradient descent to update `w` and `b`.
- Scaled the data so gradient descent runs more smoothly.
- Plotted the real house prices against the regression line.
- Found that the model converged with a final loss around `0.497`.

### 01-07-2026

- Improved the model by adding more input features:
  - `GrLivArea`
  - `OverallQual`
  - `GarageCars`
  - `TotalBsmtSF`
  - `YearBuilt`
  - `FullBath`
- Changed the model from a univariable regression model to a multivariable regression model.
- Updated the prediction formula from:

prediction = w * x + b

to:

prediction = w1*x1 + w2*x2 + w3*x3 + w4*x4 + w5*x5 + w6*x6 + b


- Used `np.zeros()` to create one starting weight for each input feature.
- Used `X_scaled @ w` to calculate predictions with multiple features.
- Used `X_scaled.T @ error` to calculate one gradient for each feature weight.
- Used `dropna()` to remove rows with missing values before training.
- Changed the graph to compare real prices against predicted prices.
- Improved the final loss from around `0.497` to around `0.231`.
- Measured the average prediction error in real house price values.

## What I Learned

- `X` usually means the input data.
- `y` usually means the label or real answer.
- `w` is the weight, which controls the slope of the line.
- `b` is the bias, which moves the line up or down.
- Loss tells me how wrong the model is.
- Gradient descent updates `w` and `b` to reduce the loss.
- A univariable regression model cannot perfectly predict house prices because price depends on many features.
- A multivariable regression model can use several inputs to make better predictions.
- `shape[1]` means the number of input columns/features.
- The `@` symbol performs matrix multiplication.
- `.T` transposes a table, which means it flips rows and columns.
- `dropna()` removes rows that contain missing values.

## Next Steps

- Compare manual gradient descent with scikit-learn's `LinearRegression`.
- Add train/test splitting.
- Measure prediction error in real money terms.
- Try adding even more useful features.
- Try using categorical features like `Neighborhood`.
