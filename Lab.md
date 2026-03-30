# 🧪 Lab – CSE 5140 (Spring 2026) – Team 2

- **[Phase 1: Neural Networks (NN)](#-phase-1-neural-networks-implementation-guide)**
- **[Phase 2: Evolutionary Algorithms (EA)](#-phase-2-evolutionary-algorithms-implementation-guide)**
- **[Phase 3: Fuzzy Systems (FS)](#-phase-3-fuzzy-systems-implementation-guide)**


<table style="width: 100%;">
<tr>
<td style="vertical-align: top; text-align: left; width: 50%; font-size: 18px;">

# 📑 Table of Contents

1. [Lab Overview](#-1-lab-overview)  
2. [Data Preparation](#-2-data-preparation)  
   - [Reproducibility](#21-reproducibility)  
   - [Data Splitting Strategy](#22-data-splitting-strategy)  
3. [Feature Engineering](#-3-feature-engineering)  
   - [Dropped Columns](#31-dropped-columns)  
   - [Engineered Features](#32-engineered-features)  
4. [Baseline Models](#-4-baseline-models)  
5. [Neural Network Model](#-5-neural-network-model)  
   - [Architecture](#51-architecture)  
   - [Model Implementation](#52-model-implementation)  
   - [Optimizer Configuration](#53-optimizer-configuration)  
   - [Training Loop](#54-training-loop)  
6. [Hyperparameter Tuning](#-6-hyperparameter-tuning)  
7. [Final Holdout Evaluation](#-7-final-holdout-evaluation)  
8. [Permutation Feature Importance](#-8-permutation-feature-importance)  
9. [Hypothesis Testing](#-9-hypothesis-testing)  
10. [Final Conclusions](#-10-final-conclusions)  
11. [Key Lessons](#-key-lessons)  
---
</td>
<td style="text-align: center; width: 50%; font-size: 18px;">

## 🖼 Phase 1 Flowchart

<p align="center">
  <img width="384" height="576" alt="Phase 1 flowchart" src="https://github.com/user-attachments/assets/cd1c9f95-f04a-4ee5-ab98-7c4482b58a4e" />
</p>

</td>
</tr>
</table>
---

# 🧪 Lab: Neural Network Analysis for Trip Duration Prediction

---

## 👥 Team Information
**Course:** CSE 5140  
**Semester:** Spring 2026  
**Project:** Trip Duration Prediction  
**Model Type:** Regression (Neural Network vs Linear Baselines)

---

# 📌 1. Lab Overview

In this lab, we build and evaluate a **Neural Network regression model** to predict the **log-transformed trip duration** using engineered spatial and temporal features.

This lab demonstrates:

- Reproducible experimentation
- Proper train/validation/holdout splitting
- Feature engineering for tabular data
- Baseline linear modeling
- Neural network architecture design
- Hyperparameter tuning
- Final holdout evaluation
- Permutation feature importance
- Statistical hypothesis testing

---

# 📂 2. Data Preparation

## 2.1 Reproducibility

To ensure consistent results across runs, we fix random seeds across all libraries.

```python
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

---

## 2.2 Dropped Columns

The following columns were removed from the feature dataset:

- `trip_id`
- `starttime`
- `stoptime`
- `tripduration` *(removed from features only)*

### Reason

- **Prevent data leakage**  
  The target variable (`tripduration`) must not be included as an input feature during model training.

- **Remove non-predictive identifiers**  
  `trip_id` is a unique identifier and does not provide useful information for predicting trip duration.

- **Exclude raw timestamp fields**  
  `starttime` and `stoptime` contain temporal data that may introduce redundancy or unintended leakage unless transformed into engineered features (e.g., hour of day or weekday).

The remaining columns are used as input features (**X**), while `tripduration` is separated as the target variable (**y**).

```python
# Separate features (X) from the target variable.
# Drop 'tripduration', 'trip_id', 'starttime', and 'stoptime'
# so they are not used as input features.
x = df.drop(columns=['tripduration', 'trip_id', 'starttime', 'stoptime'])

# Extract target variable (trip duration).
# This will be used as the response variable for modeling.
y = df['tripduration']
```

---
## 2.3 Data Splitting Strategy

We enforce strict separation:

- **50% → Final Holdout (never used during model development)**
- **50% → Model Development**
  - Training Set
  - Validation Set

```python
# Split the dataset into training and testing subsets.
# - x_train, y_train: used for model training
# - x_val, y_val: used for validation and tuning
# - x_test, y_test: final testing during development
# First split: 70% train, 30% temp (val + test)
x_train, x_temp, y_train, y_temp = train_test_split(
    x, y,
    test_size=0.30,
    random_state=42,
    shuffle=True
)

# Second split: split 30% into 15% val, 15% test
x_val, x_test, y_val, y_test = train_test_split(
    x_temp, y_temp,
    test_size=0.50,   # 50% of 30% = 15%
    random_state=42,
    shuffle=True
)
```

This prevents data leakage and ensures unbiased final evaluation.

---

# 🛠 3. Feature Engineering

## 3.1 Engineered Features

### Spatial Features
Here we extract more informative spatial features from the original start and end latitude and longitude features.
- `distance_km`
- `delta_lat`
- `to_station_idx`

### Temporal Features
The intuition behind transforming temporal features is to extract information that otherwise is not captured very well by the numeric value attached to the original feature. For example, the hours 23:00 and 0:00 are quite close to each other on a clock but not numerically, or Sunday and Monday may be close to each other on a calendar but not when represented numerically. That is why we chose to use a cyclical time encoding to capture the cyclical nature of time. Furthermore, we also engineered indicator features for periods where high traffic is expected.
- `hour_sin`
- `hour_cos`
- `is_rush_hour`

These features capture:

- Physical travel distance
- Station-level behavior
- Cyclical time-of-day patterns
- Rush hour congestion

---

# 📊 4. Baseline Models

We trained the following baseline models:

- Linear Regression
- Ridge Regression (L2 Regularization)
- Lasso Regression (L1 Regularization)

### Target Variable

$$y = \log(\text{trip duration})$$

---

## Ridge Regression Loss Function

$$Loss = \sum (y_i - \hat{y}_i)^2 + \alpha \sum \beta_j^2$$

- **Ridge Regression** is a linear regression method that adds **L2 regularization**, penalizing large coefficients to reduce overfitting and improve generalization.

- It is especially useful when features are highly correlated, as it shrinks coefficients toward zero (but not exactly zero), helping stabilize the model without performing feature selection.
#### Implementation of Ridge Regression with Cross Validation for tuning $$\alpha$$
```python
# Create a grid of alpha values (regularization strengths)
# Log-spaced from 10^-3 to 10^3 with 50 candidate values
alphas = np.logspace(-3, 3, 50)

# Initialize Ridge regression with built-in cross-validation
ridge_cv = RidgeCV(
    alphas=alphas,                 # Candidate alpha values to evaluate
    cv=5,                          # 5-fold cross-validation
    scoring="neg_mean_squared_error"  # Use negative MSE (sklearn maximizes score)
)

# Fit Ridge model on training data (log-transformed target)
ridge_cv.fit(x_Linear, y_train_log)

# Print the alpha value that achieved the best cross-validation performance
print("Best alpha selected:", ridge_cv.alpha_)

# Compute and print R² on the training data
print("R^2 value is:", ridge_cv.score(x_Linear, y_train_log))

# Evaluate on test set
y_predRidge = ridge_cv.predict(x_Linear_val)

mse_Ridge = mean_squared_error(y_val_log, y_predRidge)
print("Ridge Regression test MSE:", mse_Ridge)

rmse_Ridge = mean_squared_error(y_val_log, y_predRidge, squared=False)
print("Ridge Regression test RMSE:", rmse_Ridge)
```
---

## Lasso Loss Function
$$Loss = \sum (y_i - \hat{y}_i)^2 + \alpha \sum |\beta_j|$$
- **Lasso Regression** is a linear regression method that adds **L1 regularization**, penalizing the absolute values of coefficients to reduce overfitting and improve model simplicity.

- Unlike Ridge, Lasso can shrink some coefficients exactly to zero, effectively performing **automatic feature selection** and producing a more interpretable model.
 
#### Implementation of Lasso Regression 

```python
# Create a grid of alpha values (regularization strengths)
# Log-spaced from 10^-3 to 10^3 with 50 candidate values
alphas = np.logspace(-3, 3, 50)

# Initialize Lasso regression with built-in cross-validation
lasso_cv = LassoCV(
    alphas=alphas,                  # Candidate alpha values
    cv=5,                           # 5-fold cross-validation
    random_state=SEED,
    max_iter=10000
)

# Fit Lasso model on training data (log-transformed target)
lasso_cv.fit(x_Linear, y_train_log)

# Print best alpha selected by cross-validation
print("Best alpha selected:", lasso_cv.alpha_)

# Compute and print R² on training data
print("R^2 value is:", lasso_cv.score(x_Linear, y_train_log))

# Evaluate on test set
y_predLasso = lasso_cv.predict(x_Linear_val)

mse_Lasso = mean_squared_error(y_val_log, y_predLasso)
print("Lasso Regression test MSE:", mse_Lasso)

rmse_Lasso = mean_squared_error(y_val_log, y_predLasso, squared=False)
print("Lasso Regression test RMSE:", rmse_Lasso)
```
---

## Baseline Results (Final Holdout)

| Model  | RMSE | MAE | R² |
|--------|------|------|------|
| Linear | ≈ 0.333 | ≈ 0.247 | ≈ 0.64 |
| Ridge  | ≈ 0.333 | ≈ 0.247 | ≈ 0.64 |
| Lasso  | ≈ 0.333 | ≈ 0.247 | ≈ 0.64 |

### Observation

Regularization did not significantly change performance.  
The dataset exhibits largely linear structure.

---

# 🧠 5. Neural Network Model

## 5.1 Architecture

```
Input → 128 → 64 → 1
```

- Activation: ReLU  
- Dropout: 0.3  
- Output: Single regression value  

---

## 5.2 Model Implementation

```python
class TripDurationNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.model(x)
```

---

## 5.3 Optimizer Configuration

```python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-4
)
```

- Optimizer: Adam  
- Learning Rate: 0.001  
- Weight Decay: 0.0001  
- Batch Size: 256  

---

## 5.4 Training Loop

```python
for epoch in range(num_epochs):
    model.train()
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
```

Validation loss was monitored separately.

---

# 🔎 6. Hyperparameter Tuning

We performed:

- 30-trial Random Search
- Tuned:
  - Hidden dimension
  - Dropout
  - Learning rate
  - Weight decay

Only the validation set was used during tuning.  
The final holdout set remained untouched.

---

## Best Configuration

| Parameter | Value |
|-----------|--------|
| Hidden Dimension | 256 |
| Dropout | 0.2 |
| Learning Rate | 0.0001 |
| Weight Decay | 0.001 |

Best validation MSE (log space):

```
0.07835
```

---

# 🧪 7. Final Holdout Evaluation

Procedure:

1. Load best tuned model  
2. Evaluate once on untouched holdout set  
3. Compute final RMSE  

No additional tuning was performed after evaluation.

This guarantees an unbiased performance estimate.

---

# 📈 8. Permutation Feature Importance

**Method:**

1. Shuffle one feature at a time  
2. Measure increase in RMSE  
3. Do not retrain the model  

### Key Finding

`distance_km` is the most important feature.

This confirms:

- Travel distance is the dominant predictor of duration  
- Other engineered features provide secondary refinements  

---

# 📐 9. Hypothesis Testing

## Hypotheses

$H_0: \text{Neural Network and Ridge have equal prediction error}$

$H_1: \text{Neural Network has lower prediction error}$

---
<img width="883" height="658" alt="image" src="https://github.com/user-attachments/assets/64eff474-e4dd-48f4-ba92-9255b8a3973f" />

## R² (log) by Model

The figure shows how well each model explains the variation in trip duration using R² (higher is better).

Key points:
- **Linear Regression, Ridge, and Lasso** all have similar R² values (~0.64), meaning they explain about **64% of the variance**.
- The **Neural Network** has a higher R² (~0.74–0.75), so it explains **more of the data’s variation**.
- This indicates the neural network captures patterns better than the linear models.

Discussion:
The neural network performs best because it fits the data more accurately and can model **nonlinear relationships**, leading to improved performance.


<img width="883" height="658" alt="image" src="https://github.com/user-attachments/assets/eb524273-54f4-420a-84c2-4fc7812ade5a" />

## MAPE (%) by Model

The figure shows how accurate each model is using **MAPE (Mean Absolute Percentage Error)** — lower is better.

Key points:
- **Linear Regression, Ridge, and Lasso** all have very similar errors (~29–30%), meaning they perform almost the same.
- The **Neural Network** has a lower MAPE (~22–23%), so it makes **smaller prediction errors**.
- This suggests the neural network is **more accurate** at predicting trip duration.

Discussion:
- The neural network clearly performs better than the linear models because it reduces prediction error by a noticeable amount.


---

## Statistical Test

- Paired t-test  
- Per-sample absolute log errors  
- Final holdout set only  

### Decision Rule

Reject \(H_0\) if:

- Mean error difference > 0  
- One-sided p-value < 0.05  

---

## Conclusion

The Neural Network significantly outperforms baseline linear models.

This indicates:

- Nonlinear interactions improve prediction accuracy  
- Increased model capacity provides measurable benefit  

---

# 🏁 10. Final Conclusions

- Baseline linear models provide a strong benchmark.  
- Neural networks improve performance via nonlinear modeling.  
- Proper holdout separation prevents leakage.  
- Hyperparameter tuning significantly impacts performance.  
- Distance is the primary predictive feature.  
- Statistical testing validates model improvement.  

---

# 📚 Key Lessons

- Always maintain a strict final holdout set.  
- Feature engineering is critical for tabular models.  
- Regularization must be justified with performance evidence.  
- Neural networks require structured tuning.  
- Statistical validation strengthens experimental claims.  

---


# Phase 2 Evolutionary Algorithms
# EA Optimization Notebook Wiki

> **Audience:** High school level
> **Purpose:** Explain what the `EA_optimization.py` notebook is doing, one section at a time, in simple language.

---

## Page Title

**EA Optimization for Neural Networks: Simple Line-by-Line Guide**

---

## What this notebook is trying to do

This notebook builds a **neural network** that predicts bike trip duration, then uses an **evolutionary algorithm (EA)** to automatically search for better settings.

Think of it like this:

* A neural network is the **student** trying to solve the problem.
* The evolutionary algorithm is the **coach** that keeps testing better study strategies.
* Each round, the coach keeps the best strategies, mixes them together, adds a little randomness, and tries again.

This matches the course goal of comparing computational intelligence methods like **neural networks** and **evolutionary algorithms** in a reproducible way.

---

## Big Picture Workflow

1. Load the first **1,000,000 rows** of data.
2. Create useful features from the raw bike trip data.
3. Split the data into **train**, **validation**, and **test** sets.
4. Build a neural network from a set of hyperparameters.
5. Let the EA try many different hyperparameter combinations.
6. Score each candidate using **validation R²**.
7. Keep the best settings, create new candidates, and repeat.
8. Save the best final model.

---

# Section-by-Section Explanation

## 1) File header

```python
#!/usr/bin/env python
# coding: utf-8
```

### What this means

* The first line tells systems this file can run as a Python script.
* The second line says the file uses UTF-8 text encoding.

### Simple caption

**Caption:** These lines are like the notebook's ID card. They tell the computer how to read the file.

---

## 2) Glossary and notebook summary

The notebook starts with long markdown explanations about:

* EA terms like **population**, **mutation**, **elitism**, and **fitness**
* evaluation metrics like **MSE**, **RMSE**, **MAE**, and **R²**
* the Phase 2 goal: improve a neural network using evolutionary search

### Why this section matters

This is not executable code, but it explains the rules of the project before the real coding begins.

### Simple caption

**Caption:** This part is the notebook's “vocabulary list” and “game plan.”

---

## 3) Imports for data loading and timing

```python
import pooch
import pandas as pd
import time
import numpy as np
```

### What each line does

* `pooch` downloads the dataset safely.
* `pandas` loads and manages table-shaped data.
* `time` measures runtime.
* `numpy` handles arrays and math.

### Why this section matters

Before doing machine learning, the notebook needs tools for:

* downloading data
* reading files
* measuring speed
* doing numerical calculations

### Simple caption

**Caption:** These imports are the toolbox the notebook needs before it can start working.

---

## 4) Tracking compute budget

```python
MODEL_EVAL_COUNT = 0
START_TIME = None
MAX_EVALUATIONS = 200
```

### What this does

* `MODEL_EVAL_COUNT = 0` starts a counter for how many models have been tested.
* `START_TIME = None` prepares a variable for timing the run.
* `MAX_EVALUATIONS = 200` prevents the notebook from testing unlimited models.

### Why this matters

Evolutionary algorithms can become expensive. This notebook uses a **fixed compute budget**, which is important for fairness and reproducibility in the class project.

### Simple caption

**Caption:** This section is the notebook's spending limit. It stops the search from running forever.

---

## 5) Reproducible dataset loading

```python
DATA_URL = "https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team2/releases/download/v1.0/data.csv.gz"
DATA_HASH = "sha256:a56165ac7d7282a701e33a7c07ff6b3a9025f24c5bf84ce9462ab50f7ccd91cc"

file_path = pooch.retrieve(url=DATA_URL, known_hash=DATA_HASH)
NROWS = 1_000_000
df = pd.read_csv(file_path, nrows=NROWS, compression="gzip")
print("NROWS:", df.shape[0])
```

### Line-by-line explanation

* `DATA_URL = ...` gives the download link for the dataset.
* `DATA_HASH = ...` stores the expected SHA256 checksum.
* `pooch.retrieve(...)` downloads the file and verifies it is correct.
* `NROWS = 1_000_000` limits the notebook to the first million rows.
* `pd.read_csv(...)` loads the compressed CSV file into a DataFrame.
* `print(...)` shows how many rows were loaded.

### Why this matters

This is a **reproducibility block**:

* same source
* same row count
* same verified file
* same experiment every time

### Simple caption

**Caption:** This code makes sure everyone uses the exact same data, not a different or damaged file.

---

## 6) Feature engineering pipeline

The notebook explains that it builds smarter features from the raw bike trip data.

### Examples mentioned in the notebook

* **Manhattan distance**
* `delta_lat`
* `delta_lon`
* `capacity_diff`
* `capacity_ratio`
* cyclical time encodings

### Why this matters

Raw columns are often not enough. Feature engineering gives the model more meaningful patterns to learn from.

### Simple example code

```python
# Example idea: create directional movement features
# (illustration only)
df["delta_lat"] = df["end_lat"] - df["start_lat"]
df["delta_lon"] = df["end_lng"] - df["start_lng"]
```

### In plain English

Instead of only giving the model start and end coordinates, we also give it the **change in position**, which can help it understand the trip better.

### Simple caption

**Caption:** This section turns raw trip records into smarter clues for the model.

---

## 7) Train / validation / test split

The notebook later shows a split where validation and test come from a temporary dataset split.

```python
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42
)

print("Training size:", X_train.shape)
print("Validation size:", X_val.shape)
print("Test size:", X_test.shape)
```

### What each line does

* `train_test_split(...)` divides the temporary data into validation and test sets.
* `test_size=0.5` means half goes to validation and half goes to test.
* `random_state=42` makes the split repeatable.
* the `print(...)` lines show the sizes.

### Why this matters

The project requires a **clean evaluation process**:

* **training set** = used to learn
* **validation set** = used to choose hyperparameters
* **test set** = used once at the end for final performance

### Simple caption

**Caption:** This is like separating practice questions, quiz questions, and final exam questions.

---

## 8) TensorFlow / Keras imports

```python
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
```

### What this means

* `tensorflow` is the deep learning framework.
* `Sequential` builds a layer-by-layer neural network.
* `Dense` creates regular fully connected layers.
* `Dropout` randomly turns off some neurons during training.
* `l2` adds weight regularization.
* `Adam` is the optimizer that updates the weights.

### Simple caption

**Caption:** These are the building blocks for the neural network itself.

---

## 9) Building the neural network

```python
def build_model(params, input_dim):
    model = Sequential()

    for i in range(params["n_layers"]):
        if i == 0:
            model.add(Dense(
                units=params["neurons"],
                activation=params["activation"],
                kernel_regularizer=l2(params["l2_reg"]),
                input_shape=(input_dim,)
            ))
        else:
            model.add(Dense(
                units=params["neurons"],
                activation=params["activation"],
                kernel_regularizer=l2(params["l2_reg"])
            ))

        if params["dropout"] > 0:
            model.add(Dropout(params["dropout"]))

    model.add(Dense(1))
    optimizer = Adam(learning_rate=params["learning_rate"])
    model.compile(optimizer=optimizer, loss="mse")
    return model
```

### Line-by-line explanation

* `def build_model(params, input_dim):` starts a function that creates a model from EA-chosen settings.
* `model = Sequential()` starts an empty layer stack.
* `for i in range(params["n_layers"]):` repeats for however many hidden layers the EA wants.
* `if i == 0:` handles the first layer separately because it needs the input size.
* `Dense(...)` adds a hidden layer.

  * `units=params["neurons"]` decides how many neurons are in that layer.
  * `activation=params["activation"]` chooses a function like ReLU or tanh.
  * `kernel_regularizer=l2(...)` adds weight penalty to reduce overfitting.
  * `input_shape=(input_dim,)` tells the first layer how many input features exist.
* the `else:` block adds the remaining hidden layers.
* `if params["dropout"] > 0:` checks whether dropout should be used.
* `model.add(Dropout(...))` adds dropout after each hidden layer.
* `model.add(Dense(1))` adds the output layer for regression.
* `optimizer = Adam(...)` creates the optimizer using the chosen learning rate.
* `model.compile(...)` finalizes the model with MSE loss.
* `return model` sends the finished model back.

### In plain English

This function says: “Give me a list of settings, and I will build the exact neural network described by those settings.”

### Simple caption

**Caption:** This function is the notebook's model factory. The EA gives the blueprint, and this function builds the network.

---

## 10) EA configuration

```python
POPULATION_SIZE = 15
GENERATIONS = 10
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.3
ELITISM = 3
EPOCHS = 20
MAX_EVALUATIONS = 150
```

### What each setting means

* `POPULATION_SIZE = 15` → 15 candidate solutions per generation.
* `GENERATIONS = 10` → the search lasts 10 rounds.
* `CROSSOVER_RATE = 0.8` → crossover usually happens.
* `MUTATION_RATE = 0.3` → mutation happens fairly often.
* `ELITISM = 3` → keep the best 3 unchanged.
* `EPOCHS = 20` → each neural network trains for 20 epochs.
* `MAX_EVALUATIONS = 150` → hard cap on total model tests.

### Why this matters

These numbers define the **search behavior** of the EA.

### Simple caption

**Caption:** These are the rules of the evolutionary game.

---

## 11) Choosing what the EA optimizes

```python
USE_FEATURE_SELECTION = True
N_FEATURES = X.shape[1]
```

### What this means

* `USE_FEATURE_SELECTION = True` tells the EA to evolve both:

  * neural network hyperparameters
  * which input features to keep
* `N_FEATURES = X.shape[1]` stores how many columns/features exist.

### Why this matters

The EA is not only asking “What model settings work best?”
It is also asking “Which features should the model even use?”

### Simple caption

**Caption:** The EA is searching for both a better brain and a better set of inputs.

---

## 12) Search space

```python
SEARCH_SPACE = {
    "n_layers": (1, 4),
    "neurons": (16, 256),
    "batch_size": [4096, 8192],
    "activation": ["relu", "tanh"],
    "learning_rate": (1e-5, 1e-1),
    "dropout": (0.1, 0.5),
    "l2_reg": (1e-6, 1e-2)
}
```

### What this does

This dictionary sets the legal range for each gene.

### In plain English

The EA is only allowed to search inside these boundaries.

### Why this matters

Without search limits, the EA could waste time trying silly or unstable models.

### Simple caption

**Caption:** This is the sandbox. The EA can play anywhere inside it, but not outside it.

---

## 13) Random sampling of hyperparameters

```python
def sample_hyperparameters():
    return {
        "n_layers": np.random.randint(SEARCH_SPACE["n_layers"][0], SEARCH_SPACE["n_layers"][1] + 1),
        "neurons": np.random.randint(SEARCH_SPACE["neurons"][0], SEARCH_SPACE["neurons"][1] + 1),
        "batch_size": int(np.random.choice(SEARCH_SPACE["batch_size"])),
        "activation": np.random.choice(SEARCH_SPACE["activation"]),
        "learning_rate": 10 ** np.random.uniform(-5, -1),
        "dropout": np.random.uniform(SEARCH_SPACE["dropout"][0], SEARCH_SPACE["dropout"][1]),
        "l2_reg": 10 ** np.random.uniform(-6, -2)
    }
```

### What this does

This function creates one random set of hyperparameters.

### Important detail

The code uses **log-scale sampling** for `learning_rate` and `l2_reg`, which is smart because values like `0.0001` and `0.01` can behave very differently.

### Simple caption

**Caption:** This function rolls the dice to create one brand-new model recipe.

---

## 14) Feature mask sampling

```python
def sample_feature_mask():
    mask = np.random.randint(0, 2, size=N_FEATURES)

    if mask.sum() == 0:
        mask[np.random.randint(0, N_FEATURES)] = 1

    return mask
```

### Line-by-line explanation

* `np.random.randint(0, 2, size=N_FEATURES)` makes a 0/1 mask.
* `0` means drop the feature.
* `1` means keep the feature.
* `if mask.sum() == 0:` checks whether all features were turned off.
* if yes, it turns one random feature back on.

### Why this matters

A model cannot train with zero input features.

### Simple caption

**Caption:** This creates a feature on/off switch list and makes sure at least one switch stays on.

---

## 15) Creating one EA individual

```python
def create_individual():
    individual = {
        "hyperparameters": sample_hyperparameters()
    }

    if USE_FEATURE_SELECTION:
        individual["feature_mask"] = sample_feature_mask()

    return individual
```

### What this means

One individual contains:

* a neural network setup
* optionally a feature mask

### In plain English

An individual is one possible solution the EA wants to test.

### Simple caption

**Caption:** One individual is one “candidate student” with its own settings and feature choices.

---

## 16) Crossover

```python
def crossover(parent1, parent2):
    child1 = copy.deepcopy(parent1)
    child2 = copy.deepcopy(parent2)

    if np.random.rand() < CROSSOVER_RATE:
        for key in parent1["hyperparameters"]:
            if np.random.rand() < 0.5:
                child1["hyperparameters"][key] = parent2["hyperparameters"][key]
                child2["hyperparameters"][key] = parent1["hyperparameters"][key]

        if USE_FEATURE_SELECTION:
            point = np.random.randint(1, N_FEATURES - 1)
            child1["feature_mask"] = np.concatenate([
                parent1["feature_mask"][:point],
                parent2["feature_mask"][point:]
            ])
            child2["feature_mask"] = np.concatenate([
                parent2["feature_mask"][:point],
                parent1["feature_mask"][point:]
            ])

    return child1, child2
```

### What this does

This mixes two parents to make children.

### Two kinds of crossover here

1. **Hyperparameter crossover**

   * each hyperparameter may come from either parent
2. **Feature mask crossover**

   * the mask is split at one point and swapped

### Why `deepcopy` matters

Without it, changing a child might accidentally change a parent too.

### Simple caption

**Caption:** Crossover is like taking traits from two parents and combining them into children.

---

## 17) Fitness cache and unique keys

```python
fitness_cache = {}
MODEL_EVAL_COUNT = 0


def individual_to_key(individual):
    params = tuple(sorted(individual["hyperparameters"].items()))

    if USE_FEATURE_SELECTION:
        mask = tuple(individual["feature_mask"])
        return (params, mask)

    return params
```

### What this does

* `fitness_cache = {}` makes a dictionary for saved results.
* `individual_to_key(...)` turns an individual into a hashable key.

### Why this matters

If the same candidate shows up twice, the notebook does **not** need to retrain it again.

### Simple caption

**Caption:** This is the notebook's memory. It remembers old answers to save time.

---

## 18) Custom R² function

```python
def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    return 1 - ss_res / (ss_tot + 1e-8)
```

### What this means

This calculates the **R² score**, which tells us how well predictions match the real values.

### Simple explanation of R²

* near **1.0** = very good
* near **0** = not much better than guessing the average
* below **0** = worse than the average baseline

### Why add `1e-8`

It prevents division by zero.

### Simple caption

**Caption:** This function grades how well the model predicts trip duration.

---

## 19) Evaluating one individual

```python
def evaluate_individual(individual, X_train, y_train, X_val, y_val):
    global MODEL_EVAL_COUNT, fitness_cache

    key = individual_to_key(individual)
    if key in fitness_cache:
        return fitness_cache[key]

    if MODEL_EVAL_COUNT >= MAX_EVALUATIONS:
        return -1.0, 1e6
```

### What happens first

* the function checks whether the individual has already been tested
* if yes, it returns the saved result
* if the budget is used up, it returns a penalty score

### Why this matters

This protects runtime and keeps the search fair.

---

### Feature selection inside evaluation

```python
    params = individual["hyperparameters"]
    feature_mask = individual.get("feature_mask", None)

    X_train_used = X_train
    X_val_used = X_val

    if USE_FEATURE_SELECTION and feature_mask is not None:
        mask = feature_mask == 1
        if np.sum(mask) == 0:
            mask[np.random.randint(len(mask))] = 1

        X_train_used = X_train.loc[:, mask]
        X_val_used = X_val.loc[:, mask]
```

### What this does

* gets the candidate's settings
* gets the feature mask
* filters columns if feature selection is active
* makes sure at least one feature is selected

### Simple caption

**Caption:** This block decides which columns the model is allowed to see.

---

### Data conversion and deterministic seeds

```python
    X_train_used = X_train_used.values.astype(np.float32)
    X_val_used = X_val_used.values.astype(np.float32)
    y_train_used = y_train.values.astype(np.float32)
    y_val_used = y_val.values.astype(np.float32)

    tf.random.set_seed(42)
    np.random.seed(42)
```

### What this does

* converts pandas data into NumPy arrays
* changes data type to `float32`
* resets random seeds for reproducibility

### Why this matters

This makes sure differences in score come from the **candidate settings**, not random luck.

### Simple caption

**Caption:** This block keeps the training fair and repeatable.

---

### Training the model and making predictions

```python
    model = build_model(params, X_train_used.shape[1])

    model.fit(
        X_train_used,
        y_train_used,
        epochs=EPOCHS,
        batch_size=params["batch_size"],
        verbose=0,
        shuffle=False
    )

    preds = model.predict(X_val_used, verbose=0).flatten()
```

### What this does

* builds a neural network from the candidate's settings
* trains it on the training set
* predicts on the validation set

### Why `shuffle=False` stands out

This keeps training behavior deterministic.

### Simple caption

**Caption:** This is the moment where the candidate is actually tested.

---

### Stability checks and metrics

```python
    if np.isnan(preds).any():
        return -1.0, 1e6

    r2 = r2_score(y_val_used, preds)

    if not np.isfinite(r2):
        r2 = -1.0

    mape = np.mean(np.abs((y_val_used - preds) / (y_val_used + 1e-8))) * 100

    return r2, mape
```

### What this does

* checks for broken predictions like `NaN`
* computes `r2`
* fixes impossible values
* computes `MAPE`
* returns both scores

### Why return both?

* `R²` is the **main fitness score**
* `MAPE` is a helpful secondary error measure

### Simple caption

**Caption:** This block turns predictions into a grade the EA can use.

---

## 20) Tournament selection

```python
def tournament_selection(population, fitnesses, k=3):
    selected = []

    for _ in range(len(population)):
        indices = np.random.choice(len(population), k, replace=False)
        best_idx = indices[np.argmax([fitnesses[i] for i in indices])]
        selected.append(population[best_idx])

    return selected
```

### Line-by-line explanation

* `k=3` means each tournament compares 3 random individuals.
* `np.random.choice(...)` picks competitors.
* `np.argmax(...)` finds the best fitness among them.
* the winner gets copied into the selected pool.

### In plain English

Instead of comparing everyone to everyone, the notebook runs many small contests.

### Simple caption

**Caption:** This is survival of the fittest, but in mini-tournaments.

---

## 21) Cache key helper

```python
def make_cache_key(ind):
    params = ind["hyperparameters"]
    param_tuple = tuple(sorted(params.items()))

    feature_mask = ind.get("feature_mask", None)
    if feature_mask is not None:
        mask_tuple = tuple(feature_mask.tolist())
    else:
        mask_tuple = None

    return (param_tuple, mask_tuple)
```

### What this does

This is another helper that creates a stable identifier for each individual.

### Why it matters

Stable keys are necessary for caching, saving, and comparing individuals.

### Simple caption

**Caption:** This gives each individual a unique fingerprint.

---

## 22) Reproduction with elitism

```python
def reproduce(selected, population, fitnesses):
    import copy
    new_population = []

    cleaned_selected = []
    for ind in selected:
        if isinstance(ind, tuple):
            ind = ind[0]
        cleaned_selected.append(ind)
    selected = cleaned_selected

    best_idx = np.argsort(fitnesses)[::-1][:ELITISM]
    elites = [copy.deepcopy(population[i]) for i in best_idx]
    new_population.extend(elites)

    while len(new_population) < POPULATION_SIZE:
        p1, p2 = np.random.choice(len(selected), 2, replace=False)
        parent1 = selected[p1]
        parent2 = selected[p2]

        if isinstance(parent1, tuple):
            parent1 = parent1[0]
        if isinstance(parent2, tuple):
            parent2 = parent2[0]

        if np.random.rand() < CROSSOVER_RATE:
            child = crossover(parent1, parent2)
        else:
            child = copy.deepcopy(parent1)

        if isinstance(child, tuple):
            child = child[0]

        child = mutate(child)
        new_population.append(child)

    return new_population
```

### What this whole function does

This creates the next generation.

### Main ideas inside it

* clean up weird tuple formats
* keep the top `ELITISM` individuals unchanged
* choose parents from selected candidates
* sometimes crossover, sometimes clone
* always mutate the child
* keep going until the new population is full

### Important note

`crossover(...)` seems to return two children in another section, but here the code stores the result in one variable called `child`. That is something your team may want to double-check for consistency.

### Simple caption

**Caption:** This function builds the next generation by protecting winners and creating new kids.

---

## 23) The main evolutionary loop

```python
def run_ea():
    import time, os, json
    from joblib import Parallel, delayed

    global MODEL_EVAL_COUNT
    start_time = time.time()
```

### What this starts

This is the master controller for the whole EA search.

### Simple caption

**Caption:** This is the main game loop that runs the full evolution process.

---

### What `run_ea()` does conceptually

Inside the loop, the notebook:

1. starts with a population
2. evaluates every individual
3. records the best result of the generation
4. updates the best overall result
5. runs tournament selection
6. creates the next generation with reproduction
7. repeats for all generations
8. trains the final best model and saves it

### Simple caption

**Caption:** This is the repeated cycle of test, choose, improve, repeat.

---

## 24) Final model saving

The notebook description says the best model is saved as:

* an `.h5` file for the trained model
* a `.json` file for the chosen parameters and feature mask

### Why this matters

That makes the result:

* reproducible
* auditable
* reusable later

### Simple caption

**Caption:** This is the “save your best work” step.

---

# Extra Simple Code Walkthrough

## A tiny toy example of mutation

Below is a small teaching example that is easier than the notebook code, but shows the idea.

```python
student = {
    "learning_rate": 0.001,
    "layers": 2,
    "dropout": 0.2
}

# Example mutation
student["dropout"] = 0.3
```

### What happened?

The candidate changed a little. That small random change may make the model better or worse.

**Caption:** Mutation is a small random tweak.

---

## A tiny toy example of feature masking

```python
features = ["hour", "distance", "temperature", "wind"]
mask = [1, 0, 1, 0]

selected = [f for f, m in zip(features, mask) if m == 1]
print(selected)
```

### Output

```python
['hour', 'temperature']
```

### What happened?

The mask kept some features and dropped others.

**Caption:** The feature mask is like choosing which clues the model can use.

---

# Why this notebook fits the course project

This notebook matches the project expectations because it:

* uses a neural network as the base model
* uses an evolutionary algorithm to optimize it
* keeps training, validation, and test roles separate
* uses a fixed compute budget
* focuses on reproducibility
* supports feature selection and hyperparameter tuning together

---

# Main strengths of the notebook

* clear reproducibility controls
* fixed EA budget
* validation-safe tuning process
* robust handling of bad predictions
* feature selection built into the search
* caching to avoid repeated work

---

# Things worth checking as a team

These are not necessarily errors, but they are smart review points for GitHub discussion:

## 1. `MAX_EVALUATIONS` appears in more than one place

Make sure only one final value is being used.

## 2. `crossover()` returns two children, but `reproduce()` appears to treat the result like one child

That may need cleanup depending on the exact final notebook version.

## 3. `MODEL_EVAL_COUNT` should clearly increase after each new model evaluation

Make sure the final notebook increments it correctly.

## 4. Final test-set evaluation should happen only once at the end

That helps prevent data leakage.

---

# Short Summary for a GitHub Wiki

This notebook uses an evolutionary algorithm to improve a neural network for trip duration prediction. It loads a fixed dataset, engineers useful features, builds a neural network from candidate hyperparameters, evaluates each candidate using validation R², and evolves better solutions through selection, crossover, mutation, and elitism. It also supports feature selection, caching, and reproducible model training.

---

# Suggested Wiki Footer

**Team 2 Note:** This page explains the logic of `EA_optimization.py` in simple language for documentation, review, and presentation prep.


---

# Phase 3 fuzzy systems implementation
coming soon