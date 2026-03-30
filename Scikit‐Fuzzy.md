# 📘 Scikit-Fuzzy GitHub Wiki Guide
Scikit-Fuzzy is a Python library that allows you to build systems using fuzzy logic, which means making decisions based on degrees rather than simple yes-or-no rules. Instead of treating values as completely true or false, it works with values between 0 and 1 to represent partial truth, similar to how humans think in everyday situations. This makes it useful for handling real-world problems that involve uncertainty, such as controlling temperature, adjusting speed, or making intelligent decisions in AI systems.
## 🏠 1. Home
### 1.1 What is scikit-fuzzy?
* 🧠 A Python library for fuzzy logic systems
* 📊 Helps computers make decisions like humans (not just yes/no)
* 🔢 Works with values between 0 and 1 (degrees of truth)
### 1.2 What You Can Build
* 🌡️ Smart temperature controllers (AC, heater)
* 🚗 Car systems (speed control, braking)
* 🤖 AI decision systems
* 📈 Data clustering (grouping data)
## ⚙️ 2. Installation
### 2.1 Install Library
```python
pip install scikit-fuzzy
```
📦 Downloads the library from Python package index
### 2.2 Import in Python
```python
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import numpy as np
```
* fuzz → fuzzy math tools
* ctrl → control systems
* numpy → number handling
## 📊 3. Core Concepts
### 3.1 Fuzzy Sets
🧩 A set where values are partial
* Instead of:
   * 0 = no
   * 1 = yes
* You get:
   * 0.2, 0.5, 0.8, etc.
### 3.2 Membership Functions
📈 Functions that assign values between 0 and 1
Types:
* 🔺 Triangular (trimf)
* 🟦 Trapezoidal (trapmf)
* 🔔 Gaussian (gaussmf)
### 3.3 Universe of Discourse
🌍 Range of values
```python
x = np.arange(0, 11, 1)
```
* Means: values from 0 to 10
## 🧮 4. Membership Functions in Code
### 4.1 Example
```python
x = np.arange(0, 11, 1)
low = fuzz.trimf(x, [0, 0, 5])
```
🔹 Explanation:
* [0, 0, 5] → triangle shape
* Strong at 0, fades to 0 at 5
4.2 Interpretation
* If x = 3:
   * low ≈ 0.6
* Meaning:
   * “3 is 60% low”
## 🎛️ 5. Fuzzy Variables
### 5.1 Input (Antecedent)
```python
temp = ctrl.Antecedent(np.arange(0, 41, 1), 'temperature')
```
📥 Input variable
### 5.2 Output (Consequent)
```python
fan = ctrl.Consequent(np.arange(0, 101, 1), 'fan_speed')
```
📤 Output variable
## 📜 6. Rules System
### 6.1 Basic Rule
```python
rule = ctrl.Rule(temp['hot'], fan['fast'])
```
🔹 Meaning:
* IF temperature is hot → fan is fast
### 6.2 Logic Operators
➕ AND → minimum value
🔀 OR → maximum value
## 🔄 7. Fuzzy System Workflow
### 7.1 Steps
1. 🧊 Fuzzification
2. 📜 Rule Evaluation
3. 🔗 Aggregation
4. 🎯 Defuzzification
### 7.2 Explanation
* 🧊 Fuzzification
   * Convert input → fuzzy values
* 📜 Rule Evaluation
   * Apply IF–THEN rules
* 🔗 Aggregation
   * Combine results
* 🎯 Defuzzification
   * Convert to final number
## 🧪 8. Example: Tipping System
### 8.1 Full Example
```python
quality = ctrl.Antecedent(np.arange(0, 11, 1), 'quality')
tip = ctrl.Consequent(np.arange(0, 26, 1), 'tip')

quality['good'] = fuzz.trimf(quality.universe, [0, 5, 10])
tip['high'] = fuzz.trimf(tip.universe, [13, 25, 25])

rule = ctrl.Rule(quality['good'], tip['high'])

system = ctrl.ControlSystem([rule])
sim = ctrl.ControlSystemSimulation(system)

sim.input['quality'] = 7
sim.compute()

print(sim.output['tip'])
```
### 8.2 What Happens
* Input = 7
* Becomes:
   * partly “good”
* Rule triggers
* Output = tip value
## 📦 9. Advanced Features
### 9.1 Fuzzy Clustering
📊 Groups data with partial membership
```python
fuzz.cluster.cmeans(...)
```
* Each point belongs to multiple clusters
### 9.2 Visualization
📈 Plot membership functions
```python
quality.view()
```
## 🚀 10. Tips for Beginners
### 10.1 Start Simple
* Begin with:
   * 1 input
   * 1 output
   * 1–2 rules
### 10.2 Common Mistakes
❌ Wrong universe range

❌ Overlapping functions too little

❌ Too many rules at once
### 10.3 Learning Strategy
* Step 1: Learn membership functions
* Step 2: Build small rules
* Step 3: Combine into system
## 🧠 11. Key Takeaways
* Fuzzy logic = thinking in degrees, not yes/no
* scikit-fuzzy = tool to implement it in Python
* Main steps:
   * define variables
   * define functions
   * create rules
   * compute result