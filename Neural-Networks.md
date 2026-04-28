## What is a Neural Network?

A neural network, rather, an artificial one, is an information-processing system with its inspirations found in the brain and nervous system of living creatures. It is made up of many units referred to as neurons, which work in parallel (at the same time) to send signals to each other in directed connections.

## Differences from Traditional AI

Unlike traditional AI systems, neural networks cannot process words, logical statements, images, or any other type of symbol. All  the neural network can process are signals, which by themselves usually do not hold any clear meaning. This is neural networks are referred to as sub-symbolic.

## Why this Project Uses a Neural Network

With these in mind, why use a neural network for this project? To put it simply, neural networks are better suited for pattern recognition in raw data. If a classical AI were to attempt this, the data would need to be clearly structured and laid out to it before it can begin processing. On top of that, as more and more rules are specified to the classical AI for its task, the slower it works. Neural networks process information in a distributed parallel manner, which is why the project is using one.

## How a Neural Network Functions

Neural networks are best described using a directed graph such as the one seen below. Each of these nodes represent a neuron and the edges represent their connections to other neurons.
 
<img width="493" height="231" alt="image" src="https://github.com/user-attachments/assets/1fe7fe27-5f2f-416d-9423-d3ca320b2688" />

There are many types of neurons and traits to each neuron, but to simplify the input signals are shown coming from the left, the neurons processing the data in the center, and the output being pushed out on the right.

Similarly to classical AI, a neural network needs to be trained for a desired outcome. To convert the data to an output we want it to be, we need to adjust the weights of the connections and some other parameters such as thresholds and repeatedly test until the output is something we are satisfied with. 

---

## Additional Concepts and Project Details

---

## Types of Neural Networks

There are different kinds of neural networks, and each is used for different tasks:

- **Feedforward Neural Networks (FNN):** The simplest type. Data moves straight from input to output. This is the one used in this project.  
- **Convolutional Neural Networks (CNN):** Mostly used for images, like recognizing objects in pictures.  
- **Recurrent Neural Networks (RNN):** Used for data that comes in order, like text or time-based data.  

---

## Model Architecture Used in This Project

The neural network in this project is made of three main parts:

- **Input Layer:** Takes in data like time, distance, and other trip details  
- **Hidden Layers:** Process the data and find patterns  
- **Output Layer:** Gives the final prediction (trip duration)  

Other important parts:
- **Activation Function (ReLU):** Helps the model learn more complex patterns  
- **Loss Function (MSE):** Measures how wrong the predictions are  
- **Optimizer (Adam):** Helps the model improve during training  

---

## How the Model Learns (Training Process)

Training a neural network is like teaching it to get better over time:

1. The model takes in data  
2. It makes a prediction  
3. It compares the prediction to the real answer  
4. It adjusts itself to do better next time  
5. This repeats many times (called epochs)  

---

## How We Measure Performance

We use these to see how well the model is doing:

- **RMSE:** Shows how far off the predictions are  
- **MAE:** The average error between prediction and actual value  
- **R²:** Shows how well the model fits the data  

These help us understand if the model is accurate.

---

## Feature Importance

Feature importance tells us which inputs matter the most.

For example:
- Does distance matter more than time of day?  
- Which features help the model make better predictions?  

This helps us understand how the model makes decisions.

---

## Neural Network vs Baseline Model

We compare the neural network to a simpler model (like Linear Regression):

- **Neural Network:** Better at finding complex patterns  
- **Simple Model:** Easier to understand but less powerful  

This shows if using a neural network is worth it.

---

## Challenges and Limitations

Neural networks are useful, but they have some problems:

- They can **memorize data too much** (overfitting)  
- They need **a lot of data** to work well  
- They are **hard to understand**  
- They can take **longer to train**  

---

## Why Neural Networks for This Dataset

Neural networks are used in this project because:

- The data has **complicated patterns**  
- Simple models may not work as well  
- Neural networks can learn **non-linear relationships** (not just straight lines)  

---

## Hyperparameter Tuning (Next Phase)

Neural networks have settings that affect how they work, such as:

- Learning rate  
- Number of layers  
- Number of neurons  

In the next phase, Evolutionary Algorithms will be used to improve these settings and make the model better.

---