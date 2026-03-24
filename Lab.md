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
coming soon

---

# Phase 3 fuzzy systems implementation
coming soon