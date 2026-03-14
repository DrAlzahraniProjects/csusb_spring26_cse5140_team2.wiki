## What is sklearn?

Sklearn, also known as scikit-learn, is a free, open-source and commercially usable library for the Python programming language. Its primary use is in machine learning. As one of the most widley used machine learning frameworks, it features a huge catalogue of data pre-processing methods and machine learning algorithms. It also contains utility methods for data-science tasks, is a consistent way of running machine learning models and a declarative way of structuring a pipeline.

Given that this project is involving a neural network, it will be utilizing sklearn. We have used it for splitting training data and linear regression. 

## sklearn in Use

Below are examples of sklearn being used

Here's one for data splits
```python
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

# Load sample dataset
X, y = load_iris(return_X_y=True)

# 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)
```

And another for linear regression
```python
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
X, y = fetch_california_housing(return_X_y=True)

# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MSE:", mse)
print("R²:", r2)

# Model coefficients
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
```       


sklearn in Evolutionary Algorithm (Phase 2)

In Phase 2 of this project, sklearn is still used as a supporting library while implementing the Evolutionary Algorithm (EA). While the EA is responsible for optimizing neural network configurations, sklearn is used to handle model evaluation and data preparation tasks.

Specifically, sklearn is used for:

dataset splitting for training and validation

evaluation metrics used during EA fitness evaluation

baseline machine learning models for comparison

These tools allow the EA to evaluate candidate neural networks using standardized machine learning metrics.

Evaluation Metrics for EA

During the evolutionary optimization process, sklearn metrics are used to evaluate the performance of candidate models. These metrics act as the fitness function for the algorithm.

Two primary metrics used are:

R² Score (r2_score) – measures how well predictions match the true values

Mean Absolute Percentage Error (mean_absolute_percentage_error) – measures prediction error as a percentage

Example:

from sklearn.metrics import r2_score, mean_absolute_percentage_error

r2 = r2_score(y_val, predictions)
mape = mean_absolute_percentage_error(y_val, predictions)

print("Validation R²:", r2)
print("Validation MAPE:", mape)

These values help determine how well a neural network configuration performs during the EA search process.

Baseline Model for Comparison

Before applying the Evolutionary Algorithm, a traditional machine learning model is trained using sklearn. This provides a baseline to compare against the EA-optimized neural network.

Example using Random Forest Regression:

from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=20,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_val)

The resulting predictions are then evaluated using sklearn metrics such as r2_score and mean_absolute_percentage_error.

Role of sklearn in the EA Workflow

In the Evolutionary Algorithm workflow, sklearn is used to support the optimization process by providing:

consistent dataset splitting

standardized evaluation metrics

baseline machine learning models for benchmarking

While the EA handles mutation, crossover, and population evolution, sklearn ensures that each candidate model is evaluated using reliable and widely used machine learning tools.