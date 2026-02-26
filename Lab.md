# 🧪 Lab – CSE 5140 (Spring 2026) – Team 2

Welcome to the Lab page for **CSE 5140 – Artificial Intelligence**  
California State University, San Bernardino  
Spring 2026 – Team 2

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

- Logistic Regression
- Decision Trees
- Random Forest
- Neural Networks

Example:

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier()
model.fit(X_train, y_train)
```

---

### 🔹 Task 4: Evaluation

Evaluate models using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

```python
from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))
```

---

## 📊 Results & Analysis

Include:

- Performance comparison table
- Confusion matrix plots
- Discussion of strengths and weaknesses
- Model limitations
- Possible improvements

---

## 📈 Visualization Example

```python
import matplotlib.pyplot as plt

plt.plot(history.history['loss'])
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show()
```

---

## 📝 Deliverables

Each lab submission must include:

- ✔ Completed notebook/script
- ✔ Clean and commented code
- ✔ Visualizations
- ✔ Written analysis
- ✔ Conclusion section

---

## 📚 Academic Integrity

All submitted work must be original.  
Collaboration is allowed for discussion, but code submissions must be your own.

---

## 👥 Team Members

- Member 1
- Member 2
- Member 3
- Member 4

---

---
