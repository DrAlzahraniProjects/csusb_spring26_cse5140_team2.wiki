# 🧪 Lab – CSE 5140 (Spring 2026) – Team 2

<table style="width: 100%;">
<tr>
<td style="vertical-align: top; text-align: left; width: 50%; font-size: 18px;">

## 📑 Table of Contents

1. [Phase 1 Flowchart](#phase-1-flowchart)
2. [Overview](#-overview)
3. [Lab Environment Setup](#-lab-environment-setup)
4. [Project Structure](#-project-structure)
5. [Lab Tasks](#-lab-tasks)
6. [Results & Analysis](#-results--analysis)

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

## 📌 Overview

This lab focuses on implementing, analyzing, and evaluating AI models and techniques discussed in class.  
Each lab will involve:

- Data preprocessing
- Model implementation
- Performance evaluation
- Analysis and discussion of results
- Documentation of findings

All work should be properly structured, reproducible, and clearly documented.

---

## 🛠 Lab Environment Setup

### 1️⃣ Requirements

Ensure the following tools are installed:

- Python 3.10+
- pip
- Jupyter Notebook or VS Code
- Git

### 2️⃣ Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

If deep learning is required:

```bash
pip install torch torchvision
```

---

## 📂 Project Structure

```
project/
│
├── data/                 # Dataset files
├── notebooks/            # Jupyter notebooks
├── src/                  # Python scripts
├── results/              # Model outputs and plots
├── README.md
└── requirements.txt
```

---

## 🧠 Lab Tasks

### 🔹 Task 1: Data Loading & Exploration

- Load dataset
- Display summary statistics
- Check for missing values
- Visualize feature distributions

Example:

```python
import pandas as pd

df = pd.read_csv("data/dataset.csv")
df.head()
```

---

### 🔹 Task 2: Data Preprocessing

- Handle missing values
- Normalize/standardize features
- Encode categorical variables
- Split dataset (Train/Test)

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

---

### 🔹 Task 3: Model Implementation

Implement and compare models such as:

- Linear Regression 
- Lasso Regression (with cross validation)
- Ridge Regression (with cross validation)
- Neural Networks

Example:

```python
from sklearn.linear_model import RidgeCV

ridge_cv = RidgeCV(
    alphas=alphas,                 # Candidate alpha values to evaluate
    cv=5,                          # 5-fold cross-validation
    scoring="neg_mean_squared_error"  # Use negative MSE (sklearn maximizes score)
)

ridge_cv.fit(x_Linear, y_train_log)
```

---

### 🔹 Task 4: Evaluation

Evaluate models using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R^2

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

mse_Ridge = mean_squared_error(y_test_log, y_predRidge)  # calculates the mean squared error on the test set 
print("Ridge Regression test MSE:", mse_Ridge)

rmse_Ridge = mean_squared_error(y_test_log, y_predRidge, squared = False)  # calculates the root mean squared error on the test set 
print("Ridge Regression test RMSE:", rmse_Ridge)
```

---

## 📊 Results & Analysis

Include:

- Performance comparison table
- Hypothesis Test Statistic Table (test statistic: Baseline Performance - NN Performance)
- Interpretation of Test Statistics 
- Model limitations
- Possible improvements



---

