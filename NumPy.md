# NumPy

## What is NumPy?

NumPy (Numerical Python) is a popular Python library used for working with numbers and arrays. It is especially useful in data science and machine learning because it allows fast and efficient calculations on large datasets.

NumPy is commonly used to:

* store data in arrays
* perform mathematical operations
* prepare data for machine learning models
* support other libraries such as sklearn and neural networks

In this project, NumPy is used to handle data and support calculations needed for the Evolutionary Algorithm and neural network models.

---

## Why NumPy is Important

NumPy makes it easier and faster to work with data compared to standard Python lists.

Some key advantages include:

* faster calculations using optimized operations
* ability to work with large datasets
* simple and readable mathematical operations
* strong support for machine learning workflows

Because of these benefits, NumPy is used throughout the project whenever numerical data needs to be processed.

---

## Working with Arrays

![NumPy Array Example](https://upload.wikimedia.org/wikipedia/commons/3/31/NumPy_array_example.svg)

The main feature of NumPy is the **array**, which is similar to a list but more powerful and efficient.

Arrays allow you to:

* store large amounts of numerical data
* perform operations on entire datasets at once
* organize data into rows and columns

For example, instead of working with individual numbers, NumPy allows operations to be applied to whole arrays at the same time.

---

## Simple Example

Below is a basic example of how NumPy works:

```python
import numpy as np

numbers = np.array([1, 2, 3, 4])
result = numbers * 2

print(result)
```

This multiplies every number in the array by 2 at once, instead of using a loop.

---

## NumPy in the Evolutionary Algorithm

In Phase 2 of the project, NumPy is used to support the Evolutionary Algorithm (EA). While the EA handles optimization, NumPy is used to manage data and perform calculations efficiently.

![Evolutionary Algorithm Process](https://upload.wikimedia.org/wikipedia/commons/7/7a/Genetic_algorithm.svg)

NumPy is used in the EA for:

* generating random values for populations
* creating and modifying feature masks
* performing mathematical calculations during evaluation
* handling arrays of model parameters

These operations are important because the Evolutionary Algorithm works with many candidate solutions at once, and NumPy makes these calculations fast and efficient.

---

## Role of NumPy in the Project

Within this project, NumPy plays a key supporting role by providing tools for:

* handling numerical data
* performing fast calculations
* supporting machine learning models
* enabling efficient implementation of the Evolutionary Algorithm

While other libraries like sklearn handle model evaluation, NumPy is responsible for the underlying data operations that make everything work smoothly.

---

## Summary

NumPy is a fundamental library used throughout this project. It allows efficient handling of data and supports the calculations needed for machine learning and optimization.

By using NumPy together with sklearn and the Evolutionary Algorithm, the project is able to process data efficiently and evaluate models in a structured and reliable way.
