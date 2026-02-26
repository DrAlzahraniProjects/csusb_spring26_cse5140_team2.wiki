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