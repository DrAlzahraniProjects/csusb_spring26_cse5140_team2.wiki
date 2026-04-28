---

## What is sklearn?

Sklearn (also called **scikit-learn**) is a free and open-source library used in Python for machine learning. It is one of the most popular tools for building and testing models.

It provides:
- Tools to **prepare and organize data**
- Simple ways to **build machine learning models**
- Methods to **measure how well models perform**

In this project, sklearn is used to help with tasks like splitting data and creating simple models for comparison.

---

## How sklearn is Used

Sklearn helps make machine learning easier and more organized.

### Data Splitting

Before training a model, the data is usually split into parts:
- **Training data:** used to teach the model  
- **Testing data:** used to check how well the model works  

This helps make sure the model is not just memorizing the data.

---

### Simple Model Example

Sklearn can be used to create simple models like **Linear Regression**.

A linear regression model:
- Tries to find a straight-line relationship in the data  
- Is used as a **baseline model** to compare with more advanced models like neural networks  

---

## Phase 2: sklearn Support for the Evolutionary Algorithm

In Phase 2, sklearn is still important, even though the Evolutionary Algorithm (EA) is doing the main work.

- The **EA searches for better model settings**
- Sklearn helps **prepare data and evaluate results**

Together, they make sure everything is tested in a fair and consistent way.

---

## Data Preparation

Before testing models, the data must be organized properly.

Sklearn helps:
- Split the data into training and validation sets  
- Make sure models are tested on data they have not seen before  

This helps prevent **overfitting** and gives more accurate results.

---

## Model Evaluation

During the Evolutionary Algorithm process, many models are tested.

Sklearn provides tools to measure how good each model is.

Main metrics used:

- **R² (R-squared):** Shows how well the model explains the data  
- **MAPE (Mean Absolute Percentage Error):** Shows the average percentage error  

These metrics make it easy to compare different models.

---

## Baseline Models

Sklearn is also used to create **baseline models**.

A baseline model:
- Is a simple model used for comparison  
- Helps show if more advanced methods (like EA or neural networks) actually improve performance  

---

## Role of sklearn in the EA Workflow

Sklearn supports the overall process by:

- Preparing and organizing data  
- Splitting data into training and testing sets  
- Measuring model performance  
- Providing simple baseline models  

While the Evolutionary Algorithm improves the model, sklearn makes sure everything is **consistent, fair, and easy to compare**.

---

## Final Summary

Sklearn is an important tool in this project because it helps:
- Keep the workflow organized  
- Make testing fair and consistent  
- Provide simple models for comparison  

Even though it is not the main algorithm, it plays a key role in making the results reliable and easy to understand.

---