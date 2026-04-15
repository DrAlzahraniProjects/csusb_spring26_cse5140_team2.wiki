# CSE 5140 Computational Intelligence Project Guide

## 🧠 What Is This Project?

This project is a hands-on comparative study of three core Computational Intelligence paradigms through implementation and evaluation on selected problem domains:

- **[Phase 1: Neural Networks (NN)](#-phase-1-neural-networks-implementation-guide)**
- **[Phase 2: Evolutionary Algorithms (EA)](#-phase-2-evolutionary-algorithms-implementation-guide)**
- **[Phase 3: Fuzzy Systems (FS)](#-phase-3-fuzzy-systems-implementation-guide)**

The goal of this project is to design and assess machine learning approaches in a principled manner, emphasizing not only performance but also the practical and ethical implications of model selection. Each method must be justified through systematic evaluation under the constraints outlined in the Project Specifications and Technical FAQ.

* Model performance under varying data conditions

* Computational efficiency and resource requirements

* Transparency and ease of explanation of model behavior

* Consistency and repeatability of experimental results

# 🧠 Phase 1: Neural Networks Implementation Guide


## 📌 Overview

Phase 1 establishes a rigorous modeling pipeline using both classical statistical models and neural networks.  

The primary objectives are:

- Maintain strict data split integrity  
- Build a strong baseline model  
- Implement and tune a regularized neural network  
- Evaluate models fairly and without leakage  
- Interpret and compare results  
- Produce a fully reproducible analysis notebook  

---
<table style="width: 100%;">
<tr>
<td style="vertical-align: top; text-align: left; width: 50%; font-size: 18px;">

# 📑 Phase 1: Table of Contents

1. [Step 1: Data Preparation & Baseline](#step-1-data-preparation--baseline)
   - [Data Setup](#11-data-setup)
   - [Feature Engineering](#12-feature-engineering)
   - [Baseline Model](#13-baseline-model)
2. [Step 2: Neural Network Implementation](#step-2-neural-network-implementation)
   - [Architecture Design](#21-architecture-design)
   - [Hyperparameter Tuning](#22-hyperparameter-tuning)
   - [Model Evaluation](#23-model-evaluation)
3. [Step 3: Analysis & Finalization](#step-3-analysis--finalization)
   - [Feature Importance](#31-feature-importance)  
   - [Hypothesis Testing (H1)](#32-hypothesis-testing-h1)
   - [Notebook Finalization](#33-notebook-finalization)
4. [Success Criteria](#-success-criteria)
5. [Final Goal](#-final-goal)

---
</td>
<td style="text-align: center; width: 50%; font-size: 18px;">


# 📊 Phase 1 Workflow Overview

The diagram below summarizes the complete Phase 1 pipeline.

<p align="center">
  <img width="384" height="576" alt="Phase 1 flowchart" src="https://github.com/user-attachments/assets/cd1c9f95-f04a-4ee5-ab98-7c4482b58a4e" />
</p>

This flowchart represents the structured progression from data preparation to final evaluation and analysis.

</td>
</tr>
</table>

---

# 📚 Key Concepts

Before beginning implementation, understand the following foundational concepts:

| Concept            | Definition                                                                 |
|--------------------|----------------------------------------------------------------------------|
| Empirical Risk     | The average prediction error of a model on observed training data.        |
| Data Leakage       | When validation or test data unintentionally influences model training.   |
| Baseline Model     | A simple reference model used to compare improvements from complex models.|
| Feature Engineering| Transforming raw data into structured input variables representing patterns.|
| Regularization     | Techniques to prevent overfitting by controlling model complexity.        |
| Overfitting        | When a model performs well on training data but poorly on unseen data.    |
| Holdout Set        | A portion of data reserved exclusively for final evaluation.              |

---

# Step 1: Data Preparation & Baseline  
📅 Deadline: Thursday, Feb 12

This step ensures clean data splits and establishes a performance benchmark.

---

## 1.1 Data Setup

### Objectives

- Load all 1,000,000 rows.
- Shuffle using a fixed random seed.
- Split dataset:
  - 50% → Final Holdout Set (never use until final evaluation)
  - 50% → Development Data

### Why This Matters

The holdout set simulates real-world deployment.  
Using it during tuning invalidates evaluation results.

A fixed random seed ensures reproducibility.

---

## Development Split

From the 50% development data:

- 2/3 → Training Set
- 1/3 → Validation Set

### Purpose

| Set | Purpose |
|------|---------|
| Training | Learn model parameters |
| Validation | Hyperparameter tuning |
| Holdout | Final unbiased evaluation |

Strict separation prevents leakage.

---

## 1.2 Feature Engineering

### Definition

Feature engineering transforms raw inputs into meaningful structured predictors. The diagram below shows our implementation of our solutions to how we treated the raw data in our feature engineering.

<img width="768" height="512" alt="ChatGPT Image Feb 26, 2026, 09_40_09 AM" src="https://github.com/user-attachments/assets/1f19d753-375e-471f-8716-3b579af6ef5c" />

### Feature Families
#### Temporal Features
- Hour of day  
- Day of week  
- Month / season  
- Cyclical encodings  

#### Spatial / Distance Features
- Geographic coordinates  
- Distance-based metrics  
- Local density estimates  

#### Proxy Variables
Engineered signals approximating latent mechanisms.

### Best Practices

- Avoid target leakage  
- Normalize if needed  
- Document transformations  
- Keep preprocessing reproducible  

---

## 1.3 Baseline Model

### Definition

A simple benchmark model for comparison.

### Models to Implement

- Linear Regression  
- Ridge Regression  
- Lasso Regression  

### Evaluation Metrics

- RMSE (Root Mean Squared Error)  
- MAE (Mean Absolute Error)  
- R² (Coefficient of Determination)  

### Why Baselines Matter

If the neural network does not outperform the baseline, its complexity may not be justified.


<img width="768" height="512" alt="ChatGPT Image Feb 26, 2026, 09_54_00 AM" src="https://github.com/user-attachments/assets/f51b26fc-d803-4037-882e-46e215f1b75d" />


---

# Step 2: Neural Network Implementation  
📅 Deadline: Thursday, Feb 19

This step builds and tunes a regularized neural network.

---

## 2.1 Architecture Design

### What is a Neural Network?

A layered function approximator that learns nonlinear relationships between inputs and outputs.

### Tabular Neural Network

- Fully connected layers  
- Nonlinear activation functions  
- Regularization components  

### Regularization Methods

#### Dropout
Randomly disables neurons during training to prevent co-adaptation.

#### Weight Decay
Penalizes large weights to reduce overfitting.

---

## 2.2 Hyperparameter Tuning

### Definition

Hyperparameters are training settings not learned directly.

Examples:
- Learning rate  
- Batch size  
- Dropout rate  
- Number of layers  

### Rules

- 20–50 trials maximum  
- Tune only on validation set  
- Never access holdout set  

Document all tuning decisions.

---

## 2.3 Model Evaluation

After selecting the best validation model:

- Evaluate once on the final holdout set.
- Report:
  - RMSE  
  - MAE  
  - R²  

### Important

Repeated evaluation on holdout data causes leakage.

---

### Flowchart Of Neural Network Workflow 


<img width="768" height="512" alt="ChatGPT Image Feb 26, 2026, 09_49_15 AM" src="https://github.com/user-attachments/assets/44dbf2b2-87c1-4d3d-86d2-0dee60d46a1a" />


# Step 3: Analysis & Finalization  
📅 Deadline: Thursday, Feb 26

---

## 3.1 Feature Importance

### Definition

Measures how much each feature influences predictions.

### Methods

- SHAP values  
- Permutation importance  

Group correlated features if necessary.

---

## 3.2 Hypothesis Testing (H1)

Primary hypothesis:

> The neural network outperforms the baseline model.

Compare using:

- RMSE  
- MAE  
- R²  

Reserve MAPE for later phases.

---

## 3.3 Notebook Finalization

Ensure:

- `NN_Analysis.ipynb` runs end-to-end  
- Fixed random seeds  
- Clean modular code  
- No hard-coded paths  
- Works in NRP environment  
- Clear explanations in markdown  

---

# ✅ Success Criteria

Phase 1 is complete when:

- Data splits are reproducible and clean  
- Baseline is validated  
- Neural network is properly regularized  
- Final evaluation is unbiased  
- Feature importance is interpretable  
- Notebook executes fully and cleanly  

---

# 🎯 Final Goal

By the end of Phase 1, you should have:

- A reliable experimental framework  
- A fair comparison between simple and complex models  
- A robust neural network implementation  
- A reproducible and documented analysis pipeline

# 🧠 Phase 2: Evolutionary Algorithms Implementation Guide

<table style="width: 100%;">
<tr>
<td style="vertical-align: top; text-align: left; width: 50%; font-size: 18px;">

# 📑 Phase 2: Table of Contents

1. [Step 1: Introduction to Evolutionary Algorithms](#Step-1-introduction-to-evolutionary-algorithms)
   - [What Is an Algorithm?](#11-what-is-an-algorithm-?)
   - [What Is an Evolutionary Algorithm (EA)?](#12-what-is-an-evolutionary-algorithm-EA-?)
2. [Step 2: Biological Foundations](#Step-2-biological-foundations)
   - [Natural Selection](#21-natural-selection)
   - [Population](#22-population)
   - [Chromosome and Genes](#23-chromosome-and-genes)
   - [Mutation](#24-mutation)
   - [Crossover](#25-crossover)
3. [Step 3: Types of Evolutionary Algorithms](#Step-3-types-of-evolutionary-algorithms)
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
  <img src="https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team2/blob/main/docs/images/reference/evolAlgo_tableOfContents.png" style="max-width:100%; height:auto;">
</p> 

</td>
</tr>
</table>

# Step-1-introduction-to-evolutionary-algorithms

## what-is-an-algorithm-?

👉 An **algorithm** is a step-by-step process a computer follows to solve a problem or make a decision.

## what-is-an-evolutionary-algorithm-EA-?

👉 An **evolutionary algorithm** is a way for a computer to solve problems by copying how living things evolve over time.

----

# Step-2-biological-foundations

<table style="width: 100%;">
<tr>
<td style="vertical-align: top; text-align: left; width: 50%; font-size: 18px;">

### Biological Evolutionary Concepts

👉 **Natural Selection:** The process of choosing the best solutions.

👉 **Population:** A group of possible solutions to a problem.

👉 **Chromosome** and **Genes:** The way a solution is represented.

- Chromosome = a complete solution 

- Genes = parts of that solution

👉 **Mutation:** Small random changes made to a solution.

👉 **Crossover** Combining parts of two good solutions to create a new one.
</td>
<td style="text-align: center; width: 50%; font-size: 18px;">


<img src="https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team2/blob/main/docs/images/reference/elvoAlgo_bioFoundation.png" alt="Biological  implementation steps" width="400">

</td>
</tr>
</table>

# Step-3-types-of-evolutionary-algorithms

<table style="width: 100%;">
<tr>
<td style="vertical-align: top; text-align: left; width: 50%; font-size: 18px;">

### Algorithms

👉 **Genetic Algorithms (GA):** Solve problems by evolving coded solutions using selection, crossover, and mutation.

👉 **Genetic Programming(GP):** Evolves computer programs to automatically solve problems.

👉 **Evolutionary Strategies:** Optimizes numerical values by adjusting and improving parameters over time.

</td>
<td style="text-align: center; width: 50%; font-size: 18px;">


<img src="https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team2/blob/main/docs/images/reference/elvoAlgo_types.png" alt="Algorithms" width="400">

</td>
</tr>
</table>

---
# 🧠 Phase 3: Fuzzy Logic Implementation Guide

<table style="width: 100%;">
<tr>
<td style="vertical-align: top; text-align: left; width: 50%; font-size: 18px;">

# 📑 Phase 3: Table of Contents

1. [Introduction to Fuzzy Logic](introduction-to-fuzzy-log)
   - [What Is Fuzzy Logic?](#11-what-is-fuzzy-logic?)   
2. [Why use Fuzzy Logic](why-use-fuzzy-logic)
   - [Fuzzy Systems Applications](#21-fuzzy_systems_applications)
   - [Compare to EA](#22-compare-to-ea)
3. [Core Concepts](core-concepts)
4. [Fuzzy System Architecture](fuzzy-system-architecture)
6. [Membership Functions](membership-functions)    
6. [Rule Based System](rule-based-systems)
8. [Sensitivity Analysis of Project's Fuzzy System](sensitivity_analysis_of_project's_fuzzy_system)
9. [Fuzzy Logic Applications](fuzzy-logic-applications)

---
</td>
<td style="text-align: center; width: 50%; font-size: 18px;">

**Flow Chart**

<p align="center">
  <img src="https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team2/blob/main/docs/images/reference/FuzzyLogicImplementation.png" style="max-width:100%; height:auto;">
</p> 

</td>
</tr>
</table>

# Introduction to Fuzzy Logic

## What Is Fuzzy Logic?

- **Fuzzy logic** is a way of handling uncertainity by allowing values between 0 and 1 instead of just true/false

- Unlike **clasical logic** which assign values to either 0 or 1, fuzzy logic works with **degrees of truth**

<img width="350" height="240" alt="Fuzzy Images Assign Values to Descriptive Wording" src="https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team2/blob/main/docs/images/reference/fuzzySystem_assignmentVariable.png" />
---

# Why use Fuzzy Logic?

👉 **Fuzzy System** Applications

- Handles **uncertainity and vagueness.**  Models imprecise human language and vague terms.
- **Missing Models:** works when precise mathematical models are unavailable.
- **Approximate Reasoning:** provides understandable results with plausible reasoning.
- **Uncertain Data:** effectively handles **subjective, noisy, or imprecise** data.

👉 **Compare to EA:**

- EA = search/optimization
- Fuzzy = reasoning/decision-making

# Core Concepts

- **Fuzzy Set:** a set where elements have degrees of membership  
- **Membership Function:** defines how much something belongs (0-1)
- **Linguistic Variables:** works like **low**, **medium**, **high** 
- **Rules (IF-THEN): If** temperature is hot **THEN** fan speed is high.

---

# Fuzzy System Architecture 

## Fuzzy Sysem Variables

Is a way a computer "speaks" human words. Like warm or fast instead or using exact numbers.  It is a five part system consisting of:

- **Name:** an example would be cloudy.  
- **Term Set:** describes cloudy like partly,  
- **Universe:** range of real numbers  involved like 0%-100%.
- **Grammer:** rules that let us create more complex ideas
- **Mapping** connects each word to a mathematical fuzzy set.  The above temperature example warm = 0.6.
- **Project's variables**

<img width="768" height="512" alt="Fuzzy System Architecture" src="https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team2/blob/main/docs/images/reference/fuzzySystemVariables.png" />

## Process:

1. **Fuzzification:** tranforming precise **inputs** into **fuzzy membership degrees.**

2. **Rule Evaluation** (Inference Engine): Calculates rule firing strengths using fuzzified input values.

3. **Aggregation:** Combining rules **results** into a single fuzzy set.

4. **Output(Crisp Value):** a single precise value derived from fuzzy results. 

<img width="768" height="512" alt="Fuzzy System Architecture" src="https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team2/blob/main/docs/images/reference/FuzzyLogicArchitecture.png" />

# Membership Functions

## Common shapes 

Include **triangular, trapezoidal, and bell curves**.  These convex functions mathematically represent imprecise linguistic terms like "tall".

## Project used:

**trapezoidal/triangular** functions with overlapping terms for smooth interpretable fuzzy representation.

---

# Rule-Based System

1. **Graded Membership:** Values range 0-1, allowig partial truth and flexible classification.
2. **Linguistic Variables:** Words like **"hot"** mapped to **numerical values** via fuzzy sets.
3. **AND/OR RULEs (T-Norms, T-Cornorms):** combine comditions using min/max-based logical operations.
4. **Control Loop (Fuzzification / Defuzzification):** convert crisp inputs to fuzzy, then back to precise outputs.
5. **If-Then Logic:** rules map inputs to outputs using descriptive or mathematical relationships.
6. **Learning Rule (Hybrid System):** systems improve using neural networks or evolutionary optimization techniques.

## Project's Rule Based Construction

<img width="768" height="512" alt="Fuzzy System Architecture" src="https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team2/blob/main/docs/images/reference/ruleBasedConstruction.png" />

- **Note:** Implements Mamdani pipeline using scikit-fuzzy; all steps remain transparent.

---

# Sensitivity Analysis of Project's Fuzzy System

## 👉 Interpretation
 - Distance dominates the model.
 - Temperature matters somewhat.
 - Time has a small influence.
 - Weekend & rush hour currently do nothing

---

# Step 9: Fuzzy Logic Applications

1. **Automotive Systems:** these systems can automate complex driving tasks, such as a modeling braking distances based on imprecise variables like how "wet" a road is.

2. **Climate Control:** Fuzzy rules can describe the behavior of an air conditioner, using scaling factors to distinguish between temperatures near an "optimal" range versus those that are "much too hot" or "much too cold".