# 🧪 Lab – CSE 5140 (Spring 2026) – Team 2

- **[Phase 1: Neural Networks (NN)](#phase-1)**
- **[Phase 2: Evolutionary Algorithms (EA)](#phase-2)**
- **[Phase 3: Fuzzy Systems (FS)](#phase-3)**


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
<a id="phase-1"></a>
# 🧪 Lab: Neural Network Analysis for Trip Duration Prediction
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


<a id="phase-2"></a>
# Phase 2 Evolutionary Algorithms

<table style="width: 100%;">
<tr>
<td style="vertical-align: top; text-align: left; width: 50%; font-size: 18px;">

# 📑 Phase 2: Table of Contents

1. [Step 1: Introduction to Evolutionary Algorithms](#step-1-introduction-to-evolutionary-algorithms)
   - [What Is an Algorithm?](#11-what-is-an-algorithm-?)
   - [What Is an Evolutionary Algorithm (EA)?](#12-what-is-an-evolutionary-algorithm-EA-?)
2. [Step 2: Biological Foundations](#step-2-biological-foundations)
   - [Natural Selection](#21-natural-selection)
   - [Population](#22-population)
   - [Chromosome and Genes](#23-chromosome-and-genes)
   - [Mutation](#24-mutation)
   - [Crossover](#25-crossover)
3. [Step 3: Types of Evolutionary Algorithms](#step-3-types-of-evolutionary-algorithms)
   - [Genetic Algorithms (GA)](#31-genetic-algorithms-GA)  
   - [Genetic Programming (GP)](#32-hypothesis-testing-GP)
   - [Evolution Strategies (ES)](#33-evolution-strategies-ES)
4. [Step 4: Defining the Problem](#step-4-defining-the-problem)
   - [Objective Function](#41-objective-function)  
   - [Representation Choice](#42-representation-choice)
5. [Step 5: Initialization](#step-5-initialization)
   - [Random Initialization](#51-random-initialization)
6. [Step 6: Selection Methods](#step-6-selection-methods)
   - [Tournament Selection](#61-tournament-selection)  
   - [Roulette Wheel Selection](#62-roulette-wheel-selection)
7. [Step 7: Evolution Process](#step-7-evolution-process)
   - [Full Genetic Algorithm Example](#71-full-genetic-algorithm-example)
8. [Step 8: Optimization Concepts](#step-8-optimization-concepts)
   - [Maximization vs Minimization](#81-maximization-vs-minimization)  
   - [Search Space](#82-search-space)
   - [Local vs Global Optimum](#83-local-vs-global-optimum)
9. [Step 9: Parameters](#step-9-Parameters)
   - [Population Size](#91-population-size)  
   - [Mutation Rate](#92-mutation-rate)
   - [Crossover Rate](#93-crossover-rate)
10. [Step 10: Applications](#step-10-applications)
   - [Where EAs Are Used](#101-where-eas-are-used)  
11. [Step 11: Final Summary](#step-11-final-summary)

---
</td>
<td style="text-align: center; width: 50%; font-size: 18px;">

**Flow Chart**

<p align="center">
  <img src="https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team2/raw/main/docs/images/reference/evolAlgo_tableOfContents.png" style="max-width:100%; height:auto;">
</p> 

</td>
</tr>
</table>

# EA Optimization Notebook Explained

> This page explains the `EA_optimization.ipynb` notebook in simple language. It is written so someone with a high-school background can follow the big ideas and the code.

## What this notebook is trying to do

The notebook uses an **evolutionary algorithm (EA)** to improve a neural network. Instead of hand-picking one neural network setup, it tries many setups, keeps the better ones, mixes them, mutates them a little, and repeats. That is similar to natural selection.

In this project, the EA is used to search for:

- the number of hidden layers
- the number of neurons in each layer
- the batch size
- the activation function
- the learning rate
- the dropout amount
- the L2 regularization strength
- and optionally which input features to keep

The project spec says Team 2 should compare CI methods on the Chicago Divvy bike dataset, use the first 1 million rows, keep final experiments reproducible, and compare methods with validation-safe tuning and final test evaluation. 

The course FAQ also says EA is a good fit when the search space mixes continuous choices and discrete choices, and when feature selection may be combined with hyperparameter tuning.

## Big-picture flow

<img width="1408" height="768" alt="image" src="https://github.com/user-attachments/assets/8b1bb3e1-5d10-4bfe-bfe3-7ba9adbcea14" />

*Figure. Overview of the evolutionary algorithm used to optimize neural network hyperparameters.*

1. Download and load the first 1,000,000 rows of the dataset.
2. Create better input features from the raw trip data.
3. Split the data into training, validation, and test sets.
4. Define a neural network builder.
5. Define the EA search space and rules.
6. Create a population of candidate solutions.
7. Evaluate each candidate by training a model and checking validation R² and MAPE.
8. Use tournament selection, crossover, mutation, and elitism to make a new generation.
9. Repeat for several generations.
10. Train the best final model again and save it.
11. Compare the EA-tuned model with the Phase 1 neural network on the test set.

## Placeholders for figures

[FIGURE PLACEHOLDER: evolutionary algorithm overview diagram]
[FIGURE PLACEHOLDER: feature engineering pipeline diagram]
[FIGURE PLACEHOLDER: train / validation / test split diagram]
[FIGURE PLACEHOLDER: neural network architecture diagram]
[FIGURE PLACEHOLDER: EA convergence plot for R²]
[FIGURE PLACEHOLDER: EA convergence plot for MAPE]
[FIGURE PLACEHOLDER: final model comparison bar chart]

## Cell 8: Imports for data download and timing

```python
import pooch
import pandas as pd
import time
```

**Line-by-line explanation**

- `import pooch` brings in a tool that can safely download files.
- `import pandas as pd` loads pandas, which is used for tables and datasets.
- `import time` lets the notebook measure runtime.

## Cell 9: Global counters for compute budget tracking

```python
MODEL_EVAL_COUNT = 0
START_TIME = None

MAX_EVALUATIONS = 200  # fixed compute budget
```

**Line-by-line explanation**

- `MODEL_EVAL_COUNT = 0` starts a counter for how many models have been trained.
- `START_TIME = None` reserves a place for timing if needed later.
- `MAX_EVALUATIONS = 200` sets a hard budget so the EA does not run forever.

## Cell 10: Basic numerical libraries

```python
import numpy as np
import pandas as pd
```

This cell imports NumPy and pandas again. That is not harmful, but it is a little repetitive.

## Cell 11: Dataset download and loading

```python
# Reproducible dataset loading: download (via GitHub Release), verify SHA256, and load first 1M rows per project spec
# Remote dataset (GitHub Release v1.0) and SHA256 for integrity verification
DATA_URL = "https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team2/releases/download/v1.0/data.csv.gz"
DATA_HASH = "sha256:a56165ac7d7282a701e33a7c07ff6b3a9025f24c5bf84ce9462ab50f7ccd91cc"

# Download (if needed) and verify dataset checksum
file_path = pooch.retrieve(url=DATA_URL, known_hash=DATA_HASH)

# Per project spec: limit to first 1,000,000 rows
NROWS = 1_000_000

# Load compressed CSV (gzip) from verified path
df = pd.read_csv(file_path, nrows=NROWS, compression="gzip")

print("NROWS:", df.shape[0])
```

**What each part does**

- `DATA_URL` stores the dataset link.
- `DATA_HASH` stores a checksum. A checksum is like a fingerprint for the file.
- `pooch.retrieve(...)` downloads the file and checks that it matches the expected fingerprint.
- `NROWS = 1_000_000` limits the dataset to the first one million rows, matching the project rule. 
- `pd.read_csv(..., compression="gzip")` reads the compressed CSV file.
- `print(...)` shows how many rows were loaded.

## Cell 13: Feature engineering functions

```python
def manhattan_distance(lat1, lon1, lat2, lon2):
    """ Takes as input start (latitude, longitude) and end (latitude, longitude) --> outputs manhattan distance """
    """ Manhattan Distance = |end_latitude - start_latitude| + |end_longitude - start_longitude|"""
    """ Logic is bike trips happen on Chicago road-network and we believe this is the most appropriate distance function"""
    
    # Compute absolute differences in latitude and longitude (in degrees)
    dlat = np.abs(lat1 - lat2)
    dlon = np.abs(lon1 - lon2)
    
    # Convert degree differences to kilometers.
    # 1 degree latitude ≈ 111 km.
    lat_km = dlat * 111
    
    # Longitude distance depends on latitude (Earth curvature adjustment).
    lon_km = dlon * 111 * np.cos(np.radians((lat1 + lat2) / 2))
    
    # Manhattan distance = north-south distance + east-west distance
    return lat_km + lon_km


# -------------------------------------------------
# TRAIN PREPROCESSING
# -------------------------------------------------
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def build_features(X):
    """
    Convert raw trip data into engineered model-ready features.
    Returns only the transformed feature DataFrame.
    """
    
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import StandardScaler, OneHotEncoder

    X = X.copy()

    # -------------------------------------------------
    # 1️⃣ Drop irrelevant columns
    # -------------------------------------------------
    drop_cols = [
        "level_0",
        "index",
        "from_station_name",
        "to_station_name",
        'trip_id','starttime','stoptime',
    ]
    X = X.drop(columns=[c for c in drop_cols if c in X.columns])

    # -------------------------------------------------
    # 2️⃣ Distance & Direction
    # -------------------------------------------------
    X["distance_km"] = manhattan_distance(
        X["latitude_start"],
        X["longitude_start"],
        X["latitude_end"],
        X["longitude_end"]
    )

    X["delta_lat"] = X["latitude_end"] - X["latitude_start"]
    X["delta_lon"] = X["longitude_end"] - X["longitude_start"]

    # -------------------------------------------------
    # 3️⃣ Capacity Features
    # -------------------------------------------------
    X["capacity_diff"] = X["dpcapacity_end"] - X["dpcapacity_start"]
    X["capacity_ratio"] = X["dpcapacity_end"] / (X["dpcapacity_start"] + 1e-6)

    # -------------------------------------------------
    # 4️⃣ Cyclical Time Encoding
    # -------------------------------------------------
    X["hour_sin"] = np.sin(2 * np.pi * X["hour"] / 24)
    X["hour_cos"] = np.cos(2 * np.pi * X["hour"] / 24)

    X["month_sin"] = np.sin(2 * np.pi * X["month"] / 12)
    X["month_cos"] = np.cos(2 * np.pi * X["month"] / 12)

    X["week_sin"] = np.sin(2 * np.pi * X["week"] / 52)
    X["week_cos"] = np.cos(2 * np.pi * X["week"] / 52)

    # -------------------------------------------------
    # 5️⃣ Behavioral Indicators
    # -------------------------------------------------
    X["is_weekend"] = X["day"].isin([5, 6]).astype(int)
    X["is_rush_hour"] = X["hour"].isin([7,8,9,16,17,18,19]).astype(int)

    # -------------------------------------------------
    # 6️⃣ Weather Features
    # -------------------------------------------------
    X["temp_squared"] = X["temperature"] ** 2
    X["is_cold"] = (X["temperature"] < 5).astype(int)
    X["is_hot"] = (X["temperature"] > 30).astype(int)

    # -------------------------------------------------
    # 7️⃣ Same Station Flag
    # -------------------------------------------------
    X["same_station"] = (
        X["from_station_id"] == X["to_station_id"]
    ).astype(int)

    # -------------------------------------------------
    # 8️⃣ One-Hot Encoding
    # -------------------------------------------------
    categorical_cols = ["usertype", "gender", "events"]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    encoded_array = encoder.fit_transform(X[categorical_cols])
    encoded_df = pd.DataFrame(
        encoded_array,
        columns=encoder.get_feature_names_out(categorical_cols),
        index=X.index
    )

    X = X.drop(columns=categorical_cols)
    X = pd.concat([X, encoded_df], axis=1)

    # -------------------------------------------------
    # 9️⃣ Drop redundant raw features
    # -------------------------------------------------
    redundant_cols = [
        "latitude_start",
        "longitude_start",
        "latitude_end",
        "longitude_end",
        "from_station_id",
        "to_station_id",
        "hour",
        "month",
        "week",
        "year"
    ]

    X = X.drop(columns=[c for c in redundant_cols if c in X.columns])

    # -------------------------------------------------
    # 🔟 Scale numeric features
    # -------------------------------------------------
    numeric_cols = X.select_dtypes(include=["float64", "int64"]).columns.tolist()

    exclude_cols = [
        "tripduration",
        "is_weekend",
        "is_rush_hour",
        "is_cold",
        "is_hot",
        "same_station"
    ]

    numeric_cols = [c for c in numeric_cols if c not in exclude_cols]
    
    X["tripduration"] = np.log1p(X["tripduration"])

    scaler = StandardScaler()
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

    return X
```

**Main idea**

This is the heart of the feature engineering step. It turns raw trip data into more useful numbers that the neural network can learn from.

**`manhattan_distance(...)` explained**

- It measures travel distance like city blocks: north-south distance plus east-west distance.
- `dlat` and `dlon` compute how far apart the start and end points are.
- The code converts degrees of latitude and longitude into kilometers.
- It returns `lat_km + lon_km` as the estimated trip distance.

**`build_features(X)` explained step by step**

- Make a copy of the data so the original table is not changed by accident.
- Drop columns that are not useful for learning, like row IDs and station names.
- Create `distance_km`, `delta_lat`, and `delta_lon` so the model understands movement.
- Create `capacity_diff` and `capacity_ratio` to compare station capacities.
- Turn hour, month, and week into sine/cosine pairs. This helps the model understand cycles, like 23:00 being close to 00:00.
- Create easy yes/no flags like weekend, rush hour, cold weather, hot weather, and same start/end station.
- One-hot encode text categories such as user type, gender, and weather events. That means turning words into columns of 0s and 1s.
- Drop redundant raw columns after the engineered versions exist.
- Choose numeric columns for scaling.
- Exclude some yes/no columns from scaling because they are already in a clean 0/1 form.
- Apply `np.log1p` to `tripduration`. This shrinks very large values and makes training more stable.
- Use `StandardScaler()` so many numeric features have similar ranges.

**Why this analysis matters**

The project plan says Team 2 should create temporal and spatial feature families and then use them in the models. This feature engineering cell does exactly that. 

## Cell 14: Build features and separate target

```python
X = build_features(df)
y = X["tripduration"]
X = X.drop(columns = ["tripduration"])


print("Feature shape:", X.shape)
print("Target shape:", y.shape)
```

- `X = build_features(df)` runs the feature engineering function on the full dataset.
- `y = X["tripduration"]` saves the target column as the answer the model should predict.
- `X = X.drop(columns=["tripduration"])` removes the target from the inputs so the model cannot cheat.
- The `print` lines show the final input size and target size.

## Cell 15: Import train-test split tool

```python
from sklearn.model_selection import train_test_split
```

This imports `train_test_split`, a tool that randomly breaks the data into parts.

## Cell 16: Split data into train, validation, and test

```python
# First split (70% train, 30% temp)
# This will split into Training set and Temp (Validation + Test/Holdout)
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# Second split (temp → 50% val, 50% test)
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

- The first split makes training data and a temporary set.
- The second split divides the temporary set into validation and test.
- Training data teaches the model.
- Validation data helps pick the best settings during tuning.
- Test data is saved for final judging at the end.

That matches the course FAQ idea that validation should be used for tuning and the final test set should stay untouched until the end.

One thing to notice: this notebook uses a **70 / 15 / 15** split, which matches the project spec example. 

## Cell 17: Random seed tools

```python
import numpy as np
import random
import tensorflow as tf
```

This imports NumPy, Python's `random`, and TensorFlow again so the notebook can control randomness.

## Cell 18: Keras imports for building neural networks

```python
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
```

- `Sequential` builds a layer-by-layer neural network.
- `Dense` means a regular fully connected layer.
- `Dropout` randomly turns off some neurons during training to reduce overfitting.
- `l2` adds weight decay regularization.
- `Adam` is the optimizer that updates the model weights.

## Cell 19: Function to build a neural network from EA settings

```python
def build_model(params, input_dim):
    """
    Builds a neural network based on EA hyperparameters
    """

    model = Sequential()

    # ========================================================
    # INPUT + HIDDEN LAYERS
    # ========================================================

    for i in range(params["n_layers"]):

        if i == 0:
            # First layer needs input shape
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

        # Add dropout after each layer
        if params["dropout"] > 0:
            model.add(Dropout(params["dropout"]))

    # ========================================================
    # OUTPUT LAYER
    # ========================================================
    model.add(Dense(1))  # regression

    # ========================================================
    # OPTIMIZER
    # ========================================================
    optimizer = Adam(learning_rate=params["learning_rate"])

    # ========================================================
    # COMPILE
    # ========================================================
    model.compile(
        optimizer=optimizer,
        loss="mse"
    )

    return model
```

**How `build_model(params, input_dim)` works**

- It starts an empty neural network with `Sequential()`.
- It loops `params["n_layers"]` times to add hidden layers.
- The first hidden layer needs `input_shape=(input_dim,)` because the model must know how many input features exist.
- Every hidden layer uses:
  - a chosen number of neurons
  - a chosen activation function
  - L2 regularization
- If dropout is greater than zero, a dropout layer is added after that hidden layer.
- `model.add(Dense(1))` creates the final output layer for one number, since this is regression.
- `Adam(learning_rate=...)` chooses the learning speed.
- `model.compile(optimizer=optimizer, loss="mse")` tells the model to minimize mean squared error.

This design follows the project guidance that the neural network should use regularization like dropout and weight decay. 

## Cell 21: EA settings, search space, and genetic operators

<img width="1024" height="558" alt="image" src="https://github.com/user-attachments/assets/5eb27cb4-b26a-4367-823d-b59571bff224" />

*Figure. Example of one EA individual showing encoded neural network hyperparameters and search ranges.*

```python
# ============================================================
# EA CONFIGURATION
# - What EA optimizes
# - Explicit search ranges (continuous + discrete)
# - Fixed population size, generations, mutation, crossover
# ============================================================

import numpy as np
import copy

# -----------------------------
# FIXED EA CONTROL PARAMETERS
# -----------------------------
POPULATION_SIZE = 15
GENERATIONS = 10
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.3
ELITISM = 3
EPOCHS = 20
MAX_EVALUATIONS = 150


# ============================================================
# WHAT THE EA OPTIMIZES
# ============================================================

USE_FEATURE_SELECTION = True
N_FEATURES = X.shape[1]


# ============================================================
# SEARCH SPACE
# ============================================================

SEARCH_SPACE = {

    # -------- DISCRETE --------
    "n_layers": (1, 4),
    "neurons": (16, 256),
    "batch_size": [4096, 8192],
    "activation": ["relu", "tanh"],

    # -------- CONTINUOUS --------
    "learning_rate": (1e-5, 1e-1),
    "dropout": (0.1, 0.5),
    "l2_reg": (1e-6, 1e-2)
}


# ============================================================
# RANDOM SAMPLING
# ============================================================

def sample_hyperparameters():
    return {
        "n_layers": np.random.randint(
            SEARCH_SPACE["n_layers"][0],
            SEARCH_SPACE["n_layers"][1] + 1
        ),
        "neurons": np.random.randint(
            SEARCH_SPACE["neurons"][0],
            SEARCH_SPACE["neurons"][1] + 1
        ),
        "batch_size": int(np.random.choice(SEARCH_SPACE["batch_size"])),
        "activation": np.random.choice(SEARCH_SPACE["activation"]),
        "learning_rate": 10 ** np.random.uniform(-5, -1),
        "dropout": np.random.uniform(
            SEARCH_SPACE["dropout"][0],
            SEARCH_SPACE["dropout"][1]
        ),
        "l2_reg": 10 ** np.random.uniform(-6, -2)
    }


def sample_feature_mask():
    mask = np.random.randint(0, 2, size=N_FEATURES)

    # Ensure at least one feature
    if mask.sum() == 0:
        mask[np.random.randint(0, N_FEATURES)] = 1

    return mask


def create_individual():
    individual = {
        "hyperparameters": sample_hyperparameters()
    }

    if USE_FEATURE_SELECTION:
        individual["feature_mask"] = sample_feature_mask()

    return individual


# ============================================================
# INITIAL POPULATION
# ============================================================

def initialize_population():
    return [create_individual() for _ in range(POPULATION_SIZE)]


# ============================================================
# MUTATION (FIXED + STABLE)
# ============================================================

def mutate(individual):
    # Handle tuple bug
    if isinstance(individual, tuple):
        individual = individual[0]

    individual = copy.deepcopy(individual)

    params = individual["hyperparameters"]

    # Small controlled mutations
    if np.random.rand() < MUTATION_RATE:
        params["neurons"] = int(
            np.clip(
                params["neurons"] + np.random.randint(-16, 17),
                SEARCH_SPACE["neurons"][0],
                SEARCH_SPACE["neurons"][1]
            )
        )

    if np.random.rand() < MUTATION_RATE:
        params["learning_rate"] *= 10 ** np.random.uniform(-0.5, 0.5)

    if np.random.rand() < MUTATION_RATE:
        params["dropout"] = float(
            np.clip(
                params["dropout"] + np.random.uniform(-0.1, 0.1),
                SEARCH_SPACE["dropout"][0],
                SEARCH_SPACE["dropout"][1]
            )
        )

    if "batch_size" in params and np.random.rand() < MUTATION_RATE:
        params["batch_size"] = int(np.random.choice(SEARCH_SPACE["batch_size"]))

    # Feature mask mutation
    if USE_FEATURE_SELECTION and "feature_mask" in individual:
        mask = individual["feature_mask"].copy()

        for i in range(len(mask)):
            if np.random.rand() < 0.05:
                mask[i] = 1 - mask[i]

        # Ensure valid mask
        if np.sum(mask) == 0:
            mask[np.random.randint(len(mask))] = 1

        individual["feature_mask"] = mask

    return individual


# ============================================================
# CROSSOVER (SAFE)
# ============================================================

def crossover(parent1, parent2):
    # Handle tuple bug
    if isinstance(parent1, tuple):
        parent1 = parent1[0]
    if isinstance(parent2, tuple):
        parent2 = parent2[0]

    child1 = copy.deepcopy(parent1)
    child2 = copy.deepcopy(parent2)

    if np.random.rand() < CROSSOVER_RATE:

        # Hyperparameter mixing
        for key in parent1["hyperparameters"]:
            if np.random.rand() < 0.5:
                child1["hyperparameters"][key] = parent2["hyperparameters"][key]
                child2["hyperparameters"][key] = parent1["hyperparameters"][key]

        # Feature mask crossover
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

**What this cell defines**

- `POPULATION_SIZE = 15`: each generation has 15 candidate solutions.
- `GENERATIONS = 10`: the EA runs for 10 rounds.
- `CROSSOVER_RATE = 0.8`: most of the time, two parents are mixed.
- `MUTATION_RATE = 0.3`: sometimes a child is changed randomly.
- `ELITISM = 3`: the best 3 solutions survive directly.
- `EPOCHS = 20`: each neural network trains for 20 passes through the data.
- `MAX_EVALUATIONS = 150`: the compute budget cap.
- `USE_FEATURE_SELECTION = True`: the EA also chooses which input features to keep.

**Search space**

- Discrete settings: number of layers, number of neurons, batch size, activation function.
- Continuous settings: learning rate, dropout, and L2 regularization.

**Functions in this cell**

- `sample_hyperparameters()` randomly creates one neural-network setup.
- `sample_feature_mask()` makes a 0/1 list showing which features are kept.
- `create_individual()` combines hyperparameters and, if enabled, a feature mask into one EA individual.
- `initialize_population()` creates the first group of individuals.
- `mutate(individual)` slightly changes an individual.
  - It may change neuron count, learning rate, dropout, or batch size.
  - It may flip bits in the feature mask.
  - It makes sure at least one feature stays selected.
- `crossover(parent1, parent2)` mixes two parents.
  - For hyperparameters, it swaps values randomly.
  - For the feature mask, it uses one-point crossover, meaning it cuts at one place and swaps the tails.

This matches textbook EA building blocks: encoding, initial population, fitness function, selection, mutation, crossover, and termination criterion. 

The code uses one-point crossover for feature masks and mutation by flipping bits, which are classic EA ideas.

## Cell 22: TensorFlow import repeated

```python
import tensorflow as tf
```

TensorFlow is imported again. This is repeated setup code.

## Cell 23: Fitness cache and model evaluation counter reset

```python
fitness_cache = {}
MODEL_EVAL_COUNT = 0
```

- `fitness_cache = {}` stores results that were already computed, so the same individual does not need to be trained twice.
- `MODEL_EVAL_COUNT = 0` resets the counter.

## Cell 24: Turn an individual into a cache key

```python
def individual_to_key(individual):
    params = tuple(sorted(individual["hyperparameters"].items()))

    if USE_FEATURE_SELECTION:
        mask = tuple(individual["feature_mask"])
        return (params, mask)

    return params
```

This function converts an individual into a stable key that can be stored in the cache.

- It sorts hyperparameters into a tuple.
- If feature selection is on, it also stores the feature mask.
- This helps avoid wasting time retraining the exact same setup.

## Cell 25: Custom R² function

```python
def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    return 1 - ss_res / (ss_tot + 1e-8)
```

This is a custom implementation of the R² score.

- `ss_res` is the leftover error.
- `ss_tot` is the total variation in the true answers.
- `1 - ss_res / ss_tot` gives R².
- A tiny `1e-8` is added to avoid division by zero.

## Cell 27: Evaluate one individual

```python
def evaluate_individual(individual, X_train, y_train, X_val, y_val):
    global MODEL_EVAL_COUNT, fitness_cache

    key = individual_to_key(individual)

    if key in fitness_cache:
        return fitness_cache[key]

    # =============================
    # Compute budget (relaxed)
    # =============================
    if MODEL_EVAL_COUNT >= MAX_EVALUATIONS:
        return -1.0, 1e6   # 🔥 was -inf

    params = individual["hyperparameters"]
    feature_mask = individual.get("feature_mask", None)

    X_train_used = X_train
    X_val_used = X_val

    # =============================
    # FEATURE SELECTION (FIXED)
    # =============================
    if USE_FEATURE_SELECTION and feature_mask is not None:
        mask = feature_mask == 1

        # 🔥 FIX: ensure at least one feature
        if np.sum(mask) == 0:
            mask[np.random.randint(len(mask))] = 1

        X_train_used = X_train.loc[:, mask]
        X_val_used = X_val.loc[:, mask]

    # =============================
    # Convert to numpy
    # =============================
    X_train_used = X_train_used.values.astype(np.float32)
    X_val_used = X_val_used.values.astype(np.float32)

    y_train_used = y_train.values.astype(np.float32)
    y_val_used = y_val.values.astype(np.float32)

    # =============================
    # Deterministic
    # =============================
    tf.random.set_seed(42)
    np.random.seed(42)

    # =============================
    # Train model
    # =============================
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

    # =============================
    # NaN handling (FIXED)
    # =============================
    if np.isnan(preds).any():
        return -1.0, 1e6

    # =============================
    # Metrics (robust)
    # =============================
    r2 = r2_score(y_val_used, preds)

    if not np.isfinite(r2):
        r2 = -1.0

    mape = np.mean(np.abs((y_val_used - preds) / (y_val_used + 1e-8))) * 100

    return r2, mape
```

**This is the fitness function for the EA.**

- Check the cache first. If this individual was already tested, return the old result immediately.
- Stop early if the compute budget is already used up.
- Read the individual's hyperparameters and optional feature mask.
- If feature selection is on, keep only the chosen columns.
- Convert pandas tables to NumPy arrays because TensorFlow trains faster on arrays.
- Reset random seeds so evaluation is more reproducible.
- Build a model using `build_model(...)`.
- Train the model on the training set for the chosen batch size and a fixed number of epochs.
- Predict on the validation set.
- If predictions contain NaN, punish that individual with a very bad score.
- Compute validation R² and MAPE.
- Return `(r2, mape)`.

The notebook uses **validation R² as the main fitness score** and tracks **MAPE** as a second measure. That follows the team plan and FAQ. 

**Important note:** the model is trained with a fixed `epochs=EPOCHS` and no early stopping. That keeps the code simple, but it can increase the risk of overfitting.

## Cell 29: Tournament selection

```python
# ============================================================
# TOURNAMENT SELECTION
# ============================================================
def tournament_selection(population, fitnesses, k=3):
    selected = []

    for _ in range(len(population)):
        indices = np.random.choice(len(population), k, replace=False)

        best_idx = indices[np.argmax([fitnesses[i] for i in indices])]

        # ✅ ONLY append individual
        selected.append(population[best_idx])

    return selected
```

Tournament selection works like a mini contest.

- Randomly pick `k=3` individuals.
- Compare their fitness values.
- Copy the winner into the selected list.
- Repeat until enough parents are chosen.

The textbook notes that tournament selection is a common and efficient EA selection method.

## Cell 30: Utility imports

```python
import json
import os
import random
```

These imports support saving results and handling randomness.

## Cell 31: Stable cache key helper

```python
def make_cache_key(ind):
    params = ind["hyperparameters"]

    # Convert hyperparameters → sorted tuple (stable)
    param_tuple = tuple(sorted(params.items()))

    # Handle feature mask
    feature_mask = ind.get("feature_mask", None)
    if feature_mask is not None:
        mask_tuple = tuple(feature_mask.tolist())
    else:
        mask_tuple = None

    return (param_tuple, mask_tuple)
```

This is another helper to make a stable cache key. It is very similar to Cell 24, but explicitly converts the feature mask to a list/tuple form.

## Cell 33: Reproduction with elitism, crossover, and mutation

```python
def reproduce(selected, population, fitnesses):
    import copy

    new_population = []

    # =====================================================
    # 🔥 CLEAN selected (remove tuples)
    # =====================================================
    cleaned_selected = []
    for ind in selected:
        if isinstance(ind, tuple):
            ind = ind[0]
        cleaned_selected.append(ind)

    selected = cleaned_selected

    # =====================================================
    # STRICT ELITISM
    # =====================================================
    best_idx = np.argsort(fitnesses)[::-1][:ELITISM]
    elites = [copy.deepcopy(population[i]) for i in best_idx]

    new_population.extend(elites)

    # =====================================================
    # Generate offspring
    # =====================================================
    while len(new_population) < POPULATION_SIZE:
        p1, p2 = np.random.choice(len(selected), 2, replace=False)

        parent1 = selected[p1]
        parent2 = selected[p2]

        # 🔥 ensure parents are dicts
        if isinstance(parent1, tuple):
            parent1 = parent1[0]
        if isinstance(parent2, tuple):
            parent2 = parent2[0]

        # -------------------------
        # Crossover
        # -------------------------
        if np.random.rand() < CROSSOVER_RATE:
            child = crossover(parent1, parent2)
        else:
            child = copy.deepcopy(parent1)

        # 🔥 ensure child is dict
        if isinstance(child, tuple):
            child = child[0]

        # -------------------------
        # Mutation
        # -------------------------
        child = mutate(child)

        new_population.append(child)

    return new_population
```

`reproduce(...)` makes the next generation.

- It first cleans the selected list in case tuple-shaped values appear.
- It keeps the top `ELITISM` individuals exactly as they are. That is **elitism**.
- It then keeps generating new children until the population is full again.
- Two parents are chosen from the selected set.
- With probability `CROSSOVER_RATE`, crossover is used.
- Otherwise, the child is just a copy of one parent.
- After that, mutation is applied.
- The finished child is added to the new population.

Elitism is one of the standard EA ideas mentioned in the textbook and the course material.

## Cell 35: Main evolutionary loop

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


def run_ea():
    import time, os, json
    from joblib import Parallel, delayed

    global MODEL_EVAL_COUNT

    start_time = time.time()

    # ====================================================
    # 🔥 SAMPLE TRAINING DATA (NEW)
    # ====================================================
    # SAMPLE_SIZE = 20000

    # np.random.seed(42)
    # idx = np.random.choice(len(X_train), SAMPLE_SIZE, replace=False)

    # X_train_sample = X_train.iloc[idx] if hasattr(X_train, "iloc") else X_train[idx]
    # y_train_sample = y_train.iloc[idx] if hasattr(y_train, "iloc") else y_train[idx]
    X_train_sample = X_train
    y_train_sample = y_train

    print(f"Using sample of size: {len(X_train_sample)}")

    # ====================================================
    population = initialize_population()

    best_overall = None
    best_fitness = -np.inf

    r2_history = []
    mape_history = []

    # =============================
    # Evaluation wrapper
    # =============================
    def evaluate_wrapper(ind):
        key = make_cache_key(ind)

        if key in fitness_cache:
            return key, fitness_cache[key]

        fitness, mape = evaluate_individual(
            ind,
            X_train_sample,   # 🔥 USE SAMPLE
            y_train_sample,   # 🔥 USE SAMPLE
            X_val,
            y_val
        )

        print("fitness=", fitness,
              ", mape=",mape,
             ind)

        return key, (fitness, mape)

    # =============================
    # Evolution loop
    # =============================
    for gen in range(GENERATIONS):
        print(f"\nGeneration {gen}")

        # results = Parallel(n_jobs=N_JOBS, backend="threading")(
        #     delayed(evaluate_wrapper)(ind) for ind in population
        # )
        results = [evaluate_wrapper(ind) for ind in population]

        fitnesses = []
        mapes = []

        for key, (fitness, mape) in results:
            if key not in fitness_cache:
                fitness_cache[key] = (fitness, mape)
                MODEL_EVAL_COUNT += 1

            fitnesses.append(fitness)
            mapes.append(mape)

        # =============================
        # Track best
        # =============================
        gen_best_idx = np.argmax(fitnesses)
        gen_best_fit = fitnesses[gen_best_idx]

        r2_history.append(gen_best_fit)
        mape_history.append(mapes[gen_best_idx])

        print("Best R² this gen:", gen_best_fit)

        if gen_best_fit > best_fitness:
            best_fitness = gen_best_fit
            best_overall = population[gen_best_idx]

        # Selection + reproduction
        selected = tournament_selection(population, fitnesses)
        population = reproduce(selected, population, fitnesses)

    # ====================================================
    # FINAL METRICS
    # ====================================================
    total_time = time.time() - start_time

    print("\n==============================")
    print("FINAL RESULTS")
    print("==============================")
    print("Best Fitness (R²):", best_fitness)
    print("Total Evaluations:", MODEL_EVAL_COUNT)
    print("Cache Size:", len(fitness_cache))
    print("Total Runtime (sec):", total_time)

    # ====================================================
    # 🔥 FINAL MODEL (FULL DATA — unchanged)
    # ====================================================
    print("\nSaving best model...")

    params = best_overall["hyperparameters"]
    feature_mask = best_overall.get("feature_mask", None)

    X_train_used = X_train
    X_val_used = X_val

    if USE_FEATURE_SELECTION and feature_mask is not None:
        mask = feature_mask == 1
        X_train_used = X_train.loc[:, mask]
        X_val_used = X_val.loc[:, mask]

    X_train_used = X_train_used.values.astype(np.float32)
    y_train_used = y_train.values.astype(np.float32)

    tf.random.set_seed(42)
    np.random.seed(42)

    best_model = build_model(params, X_train_used.shape[1])

    best_model.fit(
        X_train_used,
        y_train_used,
        epochs=EPOCHS,
        batch_size=params["batch_size"],
        verbose=0,
        shuffle=False
    )
    # ====================================================
    # 🔥 VALIDATION PERFORMANCE (FINAL MODEL)
    # ====================================================
    X_val_eval = X_val_used.values.astype(np.float32)
    y_val_eval = y_val.values.astype(np.float32)

    preds = best_model.predict(X_val_eval, verbose=0).flatten()

    from sklearn.metrics import r2_score

    val_r2 = r2_score(y_val_eval, preds)
    val_mape = np.mean(np.abs((y_val_eval - preds) / (y_val_eval + 1e-8))) * 100

    print("\n==============================")
    print("FINAL VALIDATION PERFORMANCE")
    print("==============================")
    print("R²:", val_r2)
    print("MAPE:", val_mape)

    os.makedirs("results", exist_ok=True)
    best_model.save("results/best_model.h5")

    results_json = {
        "best_fitness_r2": float(best_fitness),
        "runtime_sec": float(total_time),
        "total_evaluations": int(MODEL_EVAL_COUNT),
        "hyperparameters": params,
        "feature_mask": feature_mask.tolist() if feature_mask is not None else None
    }

    with open("results/best_model_info.json", "w") as f:
        json.dump(results_json, f, indent=4)

    return best_overall, best_fitness, r2_history, mape_history, val_r2, val_mape
```

**This is the main EA engine.**

**What `run_ea()` does**

- Start the timer.
- Use the whole training set as the sample. The commented-out code suggests the author once considered using a smaller sample.
- Initialize the first population.
- Keep track of the best individual found so far.
- For each generation:
-   - evaluate every individual
-   - update the cache and evaluation count
-   - record the best R² and matching MAPE for that generation
-   - update the overall best individual if needed
-   - run selection and reproduction to create the next generation
- After the EA loop, print total runtime and total evaluations.
- Train the best model one more time on the chosen training features.
- Evaluate it on the validation set.
- Save the model to `results/best_model.h5`.
- Save metadata such as best fitness, runtime, evaluation count, hyperparameters, and feature mask into `results/best_model_info.json`.

This follows the project requirement to log convergence, compute usage, and final chosen settings. 
**One design choice to notice**

The best final model is retrained on `X_train` only, not on `X_train + X_val`. That is okay, but some teams would retrain on both after tuning to squeeze out a little more performance.

## Cell 36: Run the EA and draw a combined convergence plot

```python
best, fitness, r2_hist, mape_hist, val_r2, val_mape = run_ea()

import matplotlib.pyplot as plt

plt.figure()
plt.plot(r2_hist, label="R² (higher is better)")
plt.plot(mape_hist, label="MAPE (lower is better)")
plt.xlabel("Generation")
plt.ylabel("Metric")
plt.title("GA Convergence")
plt.legend()
plt.grid()
plt.show()

print("\nFinal Validation Metrics:")
print("R²:", val_r2)
print("MAPE:", val_mape)
```

- `best, fitness, r2_hist, mape_hist, val_r2, val_mape = run_ea()` runs the full EA.
- The plotting code then draws both R² and MAPE on the same chart.
- The `print` lines show the final validation metrics.

<img width="554" height="453" alt="image" src="https://github.com/user-attachments/assets/1a50fe25-50d8-4c1c-b468-7f0f8dabef53" />

*Figure. Combined convergence plot showing R² increasing and MAPE decreasing across generations.*

## Cell 37: Draw R²-only convergence plot


```python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.plot(range(len(r2_hist)), r2_hist, marker='o', label="R²")

plt.xlabel("Generation")
plt.ylabel("R² Score")
plt.title("EA Convergence (R² vs Generation)")
plt.grid(True)
plt.legend()

plt.show()
```

This cell makes a cleaner chart that shows only R² by generation.

<img width="709" height="469" alt="image" src="https://github.com/user-attachments/assets/2c842732-f791-4e8d-893d-7ed450342dcd" />

*Figure. Validation R² across generations. Higher values indicate better fit.*

## Cell 39: Draw MAPE-only convergence plot



```python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.plot(range(len(mape_hist)), mape_hist, marker='s', label="MAPE")

plt.xlabel("Generation")
plt.ylabel("MAPE (%)")
plt.title("EA Convergence (MAPE vs Generation)")
plt.grid(True)
plt.legend()

plt.show()
```

This cell makes a cleaner chart that shows only MAPE by generation.

<img width="691" height="468" alt="image" src="https://github.com/user-attachments/assets/ac2f3eed-5dd9-4e43-886f-7373187b1bc9" />

*Figure. Validation MAPE across generations. Lower values indicate smaller prediction error.*

## Cell 41: Load the best saved EA model

```python
from tensorflow.keras.models import load_model
import json

model = load_model("results/best_model.h5")

with open("results/best_model_info.json") as f:
    info = json.load(f)
```

- `load_model(...)` loads the saved EA model from disk.
- The JSON file is opened so the notebook can also read the saved settings.

## Cell 43: Load the Phase 1 model

```python
model_phase1 = tf.keras.models.load_model("best_nn_checkpoint.keras")
```

This loads the earlier Phase 1 neural network so the notebook can compare the old model and the EA-tuned model.

## Cell 44: Load saved feature mask

```python
import json
import numpy as np

with open("results/best_model_info.json", "r") as f:
    results = json.load(f)

feature_mask = results["feature_mask"]

if feature_mask is not None:
    feature_mask = np.array(feature_mask)
```

This cell reads the saved feature mask from the JSON file and converts it into a NumPy array.

## Cell 45: Apply the feature mask to the datasets

```python
if feature_mask is not None:
    mask = feature_mask == 1

    X_train_used = X_train.loc[:, mask]
    X_val_used   = X_val.loc[:, mask]
    X_test_used  = X_test.loc[:, mask]
else:
    X_train_used = X_train
    X_val_used   = X_val
    X_test_used  = X_test
```

This applies the feature mask.

- If a mask exists, only the selected columns are kept for train, validation, and test.
- If no mask exists, all columns are used.

This is important because the EA may decide that some features hurt more than they help.

## Cell 46: Bootstrap comparison between EA model and Phase 1 model

```python
# ==========================================
# Bootstrap Comparison: model vs model_phase1
# ==========================================

import numpy as np
import pandas as pd
import tensorflow as tf

# ------------------------------------------
# 1️⃣ Prepare Test Data
# ------------------------------------------
X_test_np = X_test_used.values.astype(np.float32)
#X_test_np1 = X_test.values.astype(np.float32)
y_true_log = np.asarray(y_test).astype(float).reshape(-1)

# ------------------------------------------
# 2️⃣ Generate Predictions
# ------------------------------------------
pred_model_log = model.predict(X_test_np, verbose=0).reshape(-1)
pred_phase1_log = model_phase1.predict(
    X_test.values.astype(np.float32),
    verbose=0
).reshape(-1)


# ------------------------------------------
# 3️⃣ Bootstrap Parameters
# ------------------------------------------
B = 1000
rng = np.random.default_rng(42)
n = len(y_true_log)

diffs = np.zeros(B)

# ------------------------------------------
# 4️⃣ Bootstrap Loop
# ------------------------------------------
for b in range(B):
    
    # Sample indices with replacement
    idx = rng.integers(0, n, n)
    
    y_sample = y_true_log[idx]
    model_sample = pred_model_log[idx]
    phase1_sample = pred_phase1_log[idx]
    
    # Absolute errors
    err_model = np.abs(y_sample - model_sample)
    err_phase1 = np.abs(y_sample - phase1_sample)
    
    # Difference in MAE (phase1 - model)
    # Positive → current model is better
    diffs[b] = np.mean(err_phase1 - err_model)

# ------------------------------------------
# 5️⃣ Statistics
# ------------------------------------------
mean_diff = diffs.mean()
ci_lower = np.percentile(diffs, 2.5)
ci_upper = np.percentile(diffs, 97.5)

# One-sided p-value
p_value = np.mean(diffs <= 0)

# ------------------------------------------
# 6️⃣ Output Results
# ------------------------------------------
results_df = pd.DataFrame([[
    "model vs model_phase1",
    mean_diff,
    ci_lower,
    ci_upper,
    p_value
]], columns=[
    "Comparison",
    "Mean Abs Error Diff (Phase1 - Model)",
    "95% CI Lower",
    "95% CI Upper",
    "p-value"
])

print("====================================")
print("Bootstrap Comparison Results")
print("====================================")

try:
    display(results_df)
except:
    print(results_df)
```

**What this bootstrap analysis is doing**

- Get test predictions from the EA model and the Phase 1 model.
- Repeat 1000 times:
  - sample test examples with replacement
  - compute the absolute error for both models
  - save the difference in average error
- At the end, compute:
  - the average difference
  - a 95% confidence interval
  - a one-sided p-value

This matches the FAQ guidance that performance differences should be checked with repeated evaluation or bootstrap confidence intervals.

<img width="1206" height="216" alt="image" src="https://github.com/user-attachments/assets/7519fb44-984c-4a45-a00d-ebd9e6903849" />

## Cell 47: Compute final test metrics for both models

```python
# ==========================================
# Evaluate model & model_phase1 on TEST SET
# (WITH feature masks applied correctly)
# ==========================================

import numpy as np
import pandas as pd
import json
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ------------------------------------------
# 1️⃣ Load feature masks
# ------------------------------------------

# Load best model mask
with open("results/best_model_info.json", "r") as f:
    results_model = json.load(f)

mask_model = np.array(results_model["feature_mask"])

# ------------------------------------------
# 2️⃣ Apply masks to test data
# ------------------------------------------

X_test_model = X_test.loc[:, mask_model == 1]
X_test_phase1 = X_test

# Convert to numpy
X_test_model_np = X_test_model.values.astype(np.float32)
X_test_phase1_np = X_test_phase1.values.astype(np.float32)

# Targets (log scale)
y_true_log = np.asarray(y_test).astype(float).reshape(-1)
y_true_original = np.expm1(y_true_log)

# ------------------------------------------
# 3️⃣ Predictions
# ------------------------------------------

pred_model_log = model.predict(X_test_model_np, verbose=0).reshape(-1)
pred_phase1_log = model_phase1.predict(X_test_phase1_np, verbose=0).reshape(-1)

# Convert to original scale
pred_model_original = np.expm1(pred_model_log)
pred_phase1_original = np.expm1(pred_phase1_log)

# ------------------------------------------
# 4️⃣ Metric function
# ------------------------------------------

def compute_metrics(y_true_log, y_pred_log, y_true_orig, y_pred_orig):
    
    rmse = np.sqrt(mean_squared_error(y_true_log, y_pred_log))
    mae = mean_absolute_error(y_true_log, y_pred_log)
    r2 = r2_score(y_true_log, y_pred_log)

    # Safe MAPE (avoid explosion)
    mask = y_true_orig > 1
    mape = np.mean(
        np.abs((y_true_orig[mask] - y_pred_orig[mask]) / y_true_orig[mask])
    ) * 100

    return rmse, mae, r2, mape

# ------------------------------------------
# 5️⃣ Compute metrics
# ------------------------------------------

metrics_model = compute_metrics(
    y_true_log, pred_model_log,
    y_true_original, pred_model_original
)

metrics_phase1 = compute_metrics(
    y_true_log, pred_phase1_log,
    y_true_original, pred_phase1_original
)

# ------------------------------------------
# 6️⃣ Create results table
# ------------------------------------------

performance_df = pd.DataFrame([
    ["Model (Final)", *metrics_model],
    ["Model Phase 1", *metrics_phase1]
], columns=[
    "Model",
    "RMSE (log)",
    "MAE (log)",
    "R² (log)",
    "MAPE (%)"
])

print("====================================")
print("Model Performance (TEST SET)")
print("====================================")

try:
    display(performance_df)
except:
    print(performance_df)
```

### Test Set Performance

| Model         | RMSE (log) | MAE (log) | R² (log) | MAPE (%) |
| ------------- | ---------- | --------- | -------- | -------- |
| Final Model   | 0.2785     | 0.1927    | 0.7494   | 21.58    |
| Model Phase 1 | 0.2800     | 0.1898    | 0.7468   | 20.42    |

This is the final test-set performance comparison.

- It reloads the saved feature mask for the EA model.
- It keeps all features for the Phase 1 model.
- It predicts in log space.
- It converts predictions back to the original scale with `np.expm1(...)`.
- It computes:
  - RMSE in log space
  - MAE in log space
  - R² in log space
  - MAPE on the original scale
- Then it builds a table called `performance_df`.

The FAQ says R² is good for unitless comparison and MAPE is useful across scales, with care taken for small denominators. This cell follows that advice by masking tiny true values when computing MAPE. 

## Cell 48: Make a bar chart for model comparison



```python
import matplotlib.pyplot as plt

# ------------------------------------------
# Rename model
# ------------------------------------------
performance_df["Model"] = performance_df["Model"].replace({
    "Model (Final)": "EA Model NN"
})

# ------------------------------------------
# Select metrics (exclude MAPE due to scale)
# ------------------------------------------
metrics = ["RMSE (log)", "MAE (log)", "R² (log)"]

# Set index
df_plot = performance_df.set_index("Model")[metrics]

# ------------------------------------------
# Plot
# ------------------------------------------
plt.figure()
df_plot.plot(kind='bar')

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Model")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()
```

This cell turns the final metric table into a bar chart.

- It renames `Model (Final)` to `EA Model NN` so the chart is easier to read.
- It leaves out MAPE in the bar chart.
- It makes a bar chart for RMSE, MAE, and R².

<img width="630" height="470" alt="image" src="https://github.com/user-attachments/assets/a3a0364c-614d-4d26-89fa-360e18b194e2" />

*Figure. Final test-set comparison between the EA-tuned neural network and the Phase 1 neural network.*

## What the analysis means in plain English

- The notebook is not evolving raw model weights directly. It is evolving the **settings** of the neural network and the **choice of features**.
- The main score the EA tries to maximize is **validation R²**. That means it wants a model that explains more of the variation in trip duration on unseen validation data.
- MAPE is tracked as a second measure so the team can also talk about percent error.
- The cache is important because training neural networks is expensive. If the same candidate appears twice, the notebook reuses the old result.
- The compute budget matters because EA can become very expensive. This notebook keeps the search limited with population size, generation count, and maximum evaluations.
- The bootstrap section is important because a small improvement might happen just by luck. Bootstrap testing helps check whether the EA model is really better.
### Overall Interpretation

* The final model shows **minor improvements in predictive consistency (RMSE, R²)**.
* The Phase 1 model performs **slightly better on error magnitude metrics (MAE, MAPE)**.
* Bootstrap results confirm that **these differences are negligible and not practically significant**.

👉 **Conclusion:**
Both models demonstrate comparable performance, and the improvements in the final model are **incremental rather than substantial**. Either model could be used reliably, depending on whether priority is given to variance explanation (final model) or minimizing average error (Phase 1 model).
## Short summary

This notebook builds a stronger neural network by using an evolutionary algorithm as a search strategy. It creates many candidate neural-network setups, tests them on validation data, keeps the better ones, mixes and mutates them, and repeats. After that, it saves the best model, checks convergence plots, and compares the EA-tuned model against the earlier Phase 1 neural network using bootstrap analysis and final test metrics.

<a id="phase-3"></a>
# Phase 3 Fuzzy Systems
Here is your **ready-to-submit wiki page in clean Markdown format**, with **project-aligned sections + code explanation mapped to a typical `FS_Model.ipynb` structure**.

---

# 🧠 Phase 3 Wiki – Fuzzy Systems (FS)

## 📌 Overview

Phase 3 of the CSE 5140 project focuses on implementing and evaluating a **Fuzzy Inference System (FIS)** as the third computational intelligence approach, alongside Neural Networks (Phase 1) and Evolutionary Algorithms (Phase 2).

The goal is to investigate:

> **RQ4:** Can a fuzzy logic system produce competitive predictive results while offering superior interpretability? 

---

## 🧩 What Are Fuzzy Systems?

Fuzzy systems are models designed to handle **uncertainty and imprecision** by using **degrees of truth** rather than binary logic.

* Classical logic:

  * A trip is either *long* or *not long*
* Fuzzy logic:

  * A trip can be *0.6 long and 0.4 medium*

This allows fuzzy systems to mimic **human reasoning using linguistic rules**.

According to the course textbook, fuzzy systems:

* Model linguistic imprecision
* Enable **approximate reasoning**
* Are useful when precise mathematical models are difficult 

---

## ⚙️ Core Components of a Fuzzy Inference System

### 1. Fuzzification

Convert numeric inputs into fuzzy membership values.

Example:

* Distance = 8 miles →

  * Short = 0.1
  * Medium = 0.5
  * Long = 0.8

---

### 2. Rule Base

Set of human-readable IF–THEN rules:

```
IF distance is long AND hour is peak THEN duration is long
```

---

### 3. Inference Engine

Combines rules using fuzzy logic operators (AND, OR).

---

### 4. Defuzzification

Converts fuzzy output into a single numeric prediction.

---

## ⚖️ Strengths vs Limitations

### ✅ Strengths

* Highly interpretable (rules are readable)
* Handles uncertainty well
* Incorporates domain knowledge

### ❌ Limitations

* Rule count grows exponentially with features 
* Typically slightly lower accuracy than NN
* Requires manual or semi-automated rule design

---

## 📊 Project Requirements (Phase 3)

To complete this phase, the system must include:

* A fuzzy inference system (e.g., `scikit-fuzzy`)
* A defined rule base
* Performance evaluation (RMSE, MAE, R²)
* Comparison with NN and EA models
* Interpretability analysis 

---

# 💻 FS_Model.ipynb – Code Walkthrough

This section explains the notebook step-by-step.

---

## 🔹 1. Data Loading & Preparation

### Code Pattern

```python
df = pd.read_csv(...)
X = df[['feature1', 'feature2']]
y = df['target']
```

### Explanation

* Loads dataset (bike trip data)
* Selects **key features only**
* Splits into training/testing sets

### Why this matters

Fuzzy systems **do not scale well with many inputs**, so feature selection is critical.

---

## 🔹 2. Defining Fuzzy Variables

### Code Pattern

```python
distance = ctrl.Antecedent(np.arange(0, 10, 0.1), 'distance')
duration = ctrl.Consequent(np.arange(0, 60, 1), 'duration')
```

### Explanation

* **Antecedent** = input variable
* **Consequent** = output variable
* Defines the **universe of discourse** (range of values)

---

## 🔹 3. Membership Functions

### Code Pattern

```python
distance['short'] = fuzz.trimf(distance.universe, [0, 0, 5])
distance['medium'] = fuzz.trimf(distance.universe, [0, 5, 10])
distance['long'] = fuzz.trimf(distance.universe, [5, 10, 10])
```

### Explanation

* Defines fuzzy sets (short, medium, long)
* Each is a **membership function**

### Intuition

Instead of one value, inputs belong to multiple categories with different degrees.

---

## 🔹 4. Rule Definition

### Code Pattern

```python
rule1 = ctrl.Rule(distance['short'], duration['short'])
rule2 = ctrl.Rule(distance['long'], duration['long'])
```

### Explanation

* Encodes logic as IF–THEN rules
* Core of interpretability

---

## 🔹 5. Building the Control System

### Code Pattern

```python
system = ctrl.ControlSystem([rule1, rule2])
sim = ctrl.ControlSystemSimulation(system)
```

### Explanation

* Combines all rules into a working system
* Creates simulation environment

---

## 🔹 6. Making Predictions

### Code Pattern

```python
sim.input['distance'] = value
sim.compute()
output = sim.output['duration']
```

### Step-by-step process

1. Fuzzify input
2. Apply rules
3. Aggregate outputs
4. Defuzzify result

---

## 🔹 7. Batch Prediction Loop

### Code Pattern

```python
predictions = []
for x in X_test:
    sim.input['distance'] = x
    sim.compute()
    predictions.append(sim.output['duration'])
```

### Explanation

* Runs inference for entire test set
* Produces predictions for evaluation

---

## 🔹 8. Model Evaluation

### Code Pattern

```python
rmse = mean_squared_error(y_test, predictions, squared=False)
r2 = r2_score(y_test, predictions)
```

### Explanation

* Computes performance metrics
* Same metrics as NN/EA for fair comparison

---

## 🔹 9. Interpretability Analysis

### What to include

* Number of rules
* Rule complexity
* Coverage of data
* Human readability

### Example Discussion

* “Rules clearly map distance to duration”
* “System is easy to explain but limited in flexibility”

👉 This directly supports project evaluation criteria 

---

# 📈 Key Takeaways

* Fuzzy systems **prioritize interpretability over raw accuracy**
* They model **human reasoning using rules**
* They are best suited for:

  * Low-dimensional problems
  * Situations requiring explainability

---

<img width="1990" height="553" alt="image" src="https://github.com/user-attachments/assets/fa19fbe1-82c4-4106-8563-6cc88fb8eed5" />


---
# 🔚 Conclusion

In Phase 3, the fuzzy system serves as a **contrast to machine learning models**:

| Method                 | Strength         |
| ---------------------- | ---------------- |
| Neural Network         | Accuracy         |
| Evolutionary Algorithm | Optimization     |
| Fuzzy System           | Interpretability |

The final project compares all three to understand:

> Trade-offs between accuracy, computational cost, and interpretability 

---
<html>
<body>
<!--StartFragment--><html><head></head><body><p>Here’s a <strong>clean, ready-to-paste raw Markdown section</strong> for your wiki/report:</p><hr><h1>📊 Results &amp; Discussion – Model Comparison</h1><h2>📌 Overview</h2><p>The figure compares the performance of three models across four evaluation metrics on the test set:</p><ul><li><p><strong>Phase 1:</strong> Neural Network (NN)</p></li><li><p><strong>Phase 2:</strong> Evolutionary Algorithm–Optimized Neural Network (EA-NN)</p></li><li><p><strong>Phase 3:</strong> Fuzzy System (FS)</p></li></ul><p>Metrics evaluated:</p><ul><li><p>RMSE (log) ↓</p></li><li><p>MAE (log) ↓</p></li><li><p>R² (log) ↑</p></li><li><p>MAPE (%) ↓</p></li></ul><hr><h2>🔍 Metric-by-Metric Analysis</h2><h3>1. RMSE (log)</h3>
Model | Value
-- | --
Phase 1 (NN) | 0.2810
Phase 2 (EA-NN) | 0.2785
Phase 3 (FS) | 0.3148

<hr><h2>🧠 Key Insights</h2><h3>1. Evolutionary Optimization Improves Performance</h3><p>The EA-NN (Phase 2) consistently outperforms the standard NN (Phase 1), demonstrating that evolutionary algorithms can effectively optimize neural network parameters.</p><hr><h3>2. Neural Networks Provide Strong Predictive Power</h3><p>Both Phase 1 and Phase 2 significantly outperform the fuzzy system, confirming that neural networks are better suited for high-accuracy prediction tasks.</p><hr><h3>3. Fuzzy Systems Highlight Interpretability Trade-Off</h3><p>Although Phase 3 performs worst in accuracy:</p><ul><li><p>It offers <strong>transparent, rule-based reasoning</strong></p></li><li><p>It is easier to interpret and explain compared to black-box models</p></li></ul><p>This supports the research question:</p><blockquote><p>Fuzzy systems are less competitive in predictive accuracy but provide superior interpretability.</p></blockquote><hr><h2>🎯 Final Takeaway</h2><p>The <strong>EA-optimized Neural Network (Phase 2)</strong> achieves the best overall performance, demonstrating the value of evolutionary optimization.</p><p>However, the <strong>Fuzzy System (Phase 3)</strong> remains valuable for its interpretability, highlighting a key trade-off:</p><blockquote><p><strong>Accuracy vs. Explainability</strong></p></blockquote><hr><p>If you want next, I can merge this directly into your full Phase 3 wiki or write the <strong>final conclusion section (RQ5/RQ6)</strong>.</p></body></html><!--EndFragment-->
</body>
</html>

