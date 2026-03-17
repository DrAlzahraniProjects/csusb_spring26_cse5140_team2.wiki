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
  <img src="https://raw.githubusercontent.com/Lettie-a-code/CSE-5120_Homework_2_codes_files/main/ea_algorithm_rev.png" style="max-width:100%; height:auto;">
</p> 

</td>
</tr>
</table>

---
# 🟢Step 1: Introduction to Evolutionary Algorithms
## 1.1 What Is an Algorithm?

* ✅ An **algorithm** is a clear, step-by-step set of instructions used to solve a problem.

* 🧠 It is like:

   * A recipe for cooking.

   * Instructions for solving a math problem.

   * Steps for assembling furniture.

* 💻 In programming, an algorithm:

   * Takes **input** (data).

   * Processes it (calculations, logic).

   * Produces **output** (result).

### 📌 Important Properties

* Must be precise.

* Must follow logical order.

* Must eventually stop.

### 📚 Key Terms

* **Variable** = a named storage box for data.

* **Loop** = repeating steps.

* **Condition** = decision using if.

### 💻 Python Example: Find Largest Number
numbers = [4, 9, 2, 7]

```python
largest = numbers[0]

for n in numbers:
    if n > largest:
        largest = n

print("Largest number:", largest) 
```

### 🧠 Explanation

* numbers is a list storing multiple values.

* The algorithm compares numbers one-by-one.

* It updates largest step-by-step.

* This demonstrates structured problem solving.

---
## 1.2 What Is an Evolutionary Algorithm (EA)?

### 🌱 Inspired by biological evolution.

### 🐾 Based on:

* Natural selection.

* Survival of the fittest.

* Mutation.

* Reproduction.

### 🧠 Instead of solving directly:

* Create many possible solutions.

* Evaluate each solution.

* Keep better ones.

* Improve them gradually.

### 🔁 Repeat process over multiple **generations**.

### 📚 Core Terms

* **Population** = group of candidate solutions.

* **Fitness** = score measuring solution quality.

* **Generation** = one cycle of improvement.

### 💻 Python Example: Random Guessing

```python
import random

target = 30
population = [random.randint(0, 50) for _ in range(5)]

def fitness(x):
    return abs(x - target)

best = min(population, key=fitness)

print("Population:", population)
print("Best guess:", best) 
```

### 🧠 Explanation

* Random guesses are generated.

* Fitness measures closeness to 30.

* Best guess is selected.

* This demonstrates evaluation and selection.

---
## 🌿 2. Biological Foundations
### 2.1 Natural Selection

* In nature:

   * Strong survive.

   * Weak disappear.

* In EA:

   * Best solutions are selected.

   * Worst are removed.

### 📚 Term

* **Selection Pressure** = how strongly best solutions are preferred.

### 💻 Python Example
```python
population = [5, 12, 25, 30]

def fitness(x):
    return abs(x - 20)

sorted_pop = sorted(population, key=fitness)
print("Best two:", sorted_pop[:2]) 
```

---
## 2.2 Population

* Population = all candidate solutions.

* Larger population:

   * More diversity.

   * Slower processing.

* Smaller population:

   * Faster.

   * Risk of missing best solution.

### 💻 Python Example
```python
population = [1, 3, 5, 7]
print("Population size:", len(population))
```
---
## 2.3 Chromosome and Genes

* **Chromosome** = full solution.

* **Gene** = part of solution.

### Representation Types

* Binary (10101)

* Integer (5)

* Float (3.14)

* List ([2,4,6])

### 💻 Python Example
```python
chromosome = [1, 0, 1, 0]
print("Gene 0:", chromosome[0])
```

---
### 2.4 Mutation

* Small random change.

* Adds diversity.

* Prevents local optimum trapping.

### 💻 Python Example
```python
import random

x = 10
x += random.choice([-1, 1])
print("Mutated x:", x)
```

---
## 2.5 Crossover

* Combine two parents.

* Mix their genes.

* Creates new child.

### 💻 Python Example
```python
parent1 = 8
parent2 = 4
child = (parent1 + parent2) // 2
print("Child:", child)
```
---
# 🧪 3. Types of Evolutionary Algorithms
## 3.1 Genetic Algorithms (GA)

* Uses selection, crossover, mutation.

* Often binary representation.

* Used in optimization problems.

---
## 3.2 Genetic Programming (GP)

* Evolves mathematical expressions.

* Solutions are functions.

### 💻 Example
```python
functions = [
    lambda x: x + 1,
    lambda x: x * 2
]

for f in functions:
    print(f(5))
```
---
## 3.3 Evolution Strategies (ES)

* Focus more on mutation.

* Used for real-valued problems.

### 💻 Example
```python
import random

x = 2.5
x += random.uniform(-0.5, 0.5)
print(x)
```
# ⚙️ 4. Defining the Problem
## 4.1 Objective Function

* Defines what to optimize.

* Example: minimize |x² - 16|.

### 💻 Example
```python
def fitness(x):
    return abs(x*x - 16)
```
---
## 4.2 Representation Choice

* Must match problem type.

* Example:

   * Binary for yes/no.

   * Float for decimals.

---
# 🎲 5. Initialization
## 5.1 Random Initialization

* Start with random solutions.

* Ensures diversity.

### 💻 Example
```python
import random
population = [random.randint(-5, 5) for _ in range(10)]
print(population)
```
---
# 🏅 6. Selection Methods
## 6.1 Tournament Selection

* Pick few randomly.

* Choose best among them.

### 💻 Example
```python
import random

contestants = random.sample(population, 3)
winner = min(contestants, key=fitness)
```
---
## 6.2 Roulette Wheel Selection

* Probability proportional to fitness.

* Better solutions more likely chosen.

# 🔁 7. Evolution Process
## 7.1 Full Genetic Algorithm Example
```python
import random

def fitness(x):
    return abs(x*x - 16)

population = [random.randint(-10, 10) for _ in range(20)]

for generation in range(50):

    best = min(population, key=fitness)

    if fitness(best) == 0:
        break

    population = sorted(population, key=fitness)[:10]

    children = []
    while len(children) < 10:
        p1, p2 = random.sample(population, 2)
        child = (p1 + p2) // 2
        child += random.choice([-1, 0, 1])
        children.append(child)

    population += children

print("Best solution:", best)
```
### 🧠 Explanation

* Random start.

* Keep best half.

* Create children.

* Mutate slightly.

* Repeat.

* Gradually improves.

---
# 📚 8. Optimization Concepts
## 8.1 Maximization vs Minimization

* Maximize = make large.

* Minimize = make small.

---
## 8.2 Search Space

* All possible solutions.

* Larger space = harder problem.

---
## 8.3 Local vs Global Optimum

* **Local optimum** = best nearby.

* **Global optimum** = best overall.

* Mutation helps escape local traps.

---
# ⚙️ 9. Parameters
## 9.1 Population Size

* Affects speed and diversity.

---
## 9.2 Mutation Rate

* Too high → random behavior.

* Too low → stuck.

---
## 9.3 Crossover Rate

* Often 70–90%.

---
# 🚀 10. Applications
## 10.1 Where EAs Are Used

* Machine learning

* Robotics

* Engineering design

* Game AI

* Scheduling problems

## 🏁 11. Final Summary

* Evolutionary Algorithms mimic nature.

* Use population-based search.

* Apply selection, crossover, mutation.

* Improve gradually over generations.

* Flexible and powerful for complex problems.

# 🧠 Phase 3: Fuzzy Systems Implementation Guide

Coming soon!
