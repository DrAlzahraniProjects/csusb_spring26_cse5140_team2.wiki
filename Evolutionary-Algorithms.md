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