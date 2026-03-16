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


## Phase 2: sklearn Support for the Evolutionary Algorithm

In Phase 2 of the project, sklearn continues to play an important supporting role while the Evolutionary Algorithm (EA) is used to improve neural network configurations. The EA searches for better model settings, while sklearn provides reliable tools for preparing data and evaluating model performance.

Together, these tools help ensure that models are tested in a consistent and fair way.

---

### Data Preparation

Before the Evolutionary Algorithm begins testing different model configurations, the dataset must be organized properly. Sklearn helps divide the dataset into separate portions for training and validation.

This process allows the model to be trained on one portion of the data and evaluated on another portion it has not seen before. Doing this helps prevent overfitting and provides a more accurate measure of how well the model performs.

---

### Model Evaluation

During the Evolutionary Algorithm process, many candidate models are generated and tested. To determine which models perform best, sklearn provides evaluation metrics that measure prediction accuracy.

The main evaluation metrics used in this project are:

* **R² (R-squared):** Measures how well the model explains the variation in the data.
* **Mean Absolute Percentage Error (MAPE):** Measures the average percentage difference between predicted values and actual values.

These metrics allow the project to compare different model configurations in a clear and standardized way.

---

### Baseline Models

Sklearn is also used to create baseline machine learning models. A baseline model is a standard model used for comparison.

By comparing the results of the Evolutionary Algorithm with these baseline models, it becomes easier to determine whether the optimization process improves performance.

---

### Role of sklearn in the EA Workflow

Within the overall project workflow, sklearn provides the tools needed to support the optimization process.

Its main contributions include:

* preparing and organizing the dataset
* dividing data for training and validation
* measuring model performance with standardized metrics
* providing baseline models for comparison

While the Evolutionary Algorithm focuses on improving model configurations, sklearn ensures that each model is evaluated consistently and reliably.

Together, these tools help create a structured and reproducible machine learning workflow for the project.

