## 📌 What is PyTorch?

PyTorch is an open-source Python library used for:

🧠 Deep Learning

👁 Computer Vision

🗣 Natural Language Processing

🔊 Audio Processing

🤖 Research & AI Systems

It allows you to:

* Build neural networks

* Automatically compute gradients

* Train models efficiently

* Run computations on GPUs

## 🏗 How PyTorch Is Structured

PyTorch is organized into several core components:

```torch
├── tensors
├── autograd
├── nn (neural networks)
├── optim (optimizers)
├── utils (data loading)
└── cuda (GPU support)
```

## 1️⃣ Tensors (The Foundation of Everything)

A tensor is a multi-dimensional array (like NumPy arrays).

Examples
```python
import torch

# Scalar (0D)
a = torch.tensor(5)

# Vector (1D)
b = torch.tensor([1, 2, 3])

# Matrix (2D)
c = torch.tensor([[1, 2], [3, 4]])

# 3D tensor
d = torch.randn(2, 3, 4)
```</pre>
Tensor Operations

<pre>```python
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])

print(x + y)
print(x * y)
print(torch.mean(x))
```
Tensor Shapes

Understanding shapes is VERY important.
```python
x = torch.randn(5, 3)
print(x.shape)   # torch.Size([5, 3])
```
Shape example meanings:

* [batch_size, features]

* [batch_size, channels, height, width] (images)

## 2️⃣ Autograd (Automatic Differentiation)

PyTorch automatically tracks operations to compute gradients.

Why Gradients Matter

Gradients tell us:

“How should I change this weight to reduce error?”

Example
```python
x = torch.tensor(3.0, requires_grad=True)
y = x**2 + 2*x
y.backward()

print(x.grad)
```
PyTorch builds a computation graph automatically.

<html>
<body>
<!--StartFragment--><h1 data-start="2032" data-end="2066">3️⃣ Neural Networks (<code data-start="2055" data-end="2065">torch.nn</code>)</h1>
<p data-start="2068" data-end="2103">Neural networks are made of layers.</p>
<p data-start="2105" data-end="2119">Common layers:</p>
<div class="TyagGW_tableContainer"><div tabindex="-1" class="group TyagGW_tableWrapper flex flex-col-reverse w-fit">
Layer | Purpose
-- | --
nn.Linear | Fully connected layer
nn.ReLU | Activation function
nn.Sigmoid | Activation
nn.Conv2d | Convolution (images)
nn.LSTM | Sequence models

</div></div><!--EndFragment-->
</body>
</html>

Building a Simple Network
```python
import torch.nn as nn

class SimpleNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(10, 5)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(5, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

model = SimpleNN()
```

## 4️⃣ Loss Functions
<html>
<body>
<!--StartFragment--><p data-start="2768" data-end="2808">Loss measures how wrong predictions are.</p>
<p data-start="2810" data-end="2824">Common losses:</p>
<div class="TyagGW_tableContainer"><div tabindex="-1" class="group TyagGW_tableWrapper flex flex-col-reverse w-fit">
Loss | Used For
-- | --
MSELoss | Regression
CrossEntropyLoss | Classification
BCELoss | Binary classification

</div></div><!--EndFragment-->
</body>
</html>
Example:
```python
loss_fn = nn.MSELoss()
```
## 5️⃣ Optimizers (torch.optim)
<html>
<body>
<!--StartFragment--><p data-start="3059" data-end="3091">Optimizers update model weights.</p>
<p data-start="3093" data-end="3105">Common ones:</p>
<div class="TyagGW_tableContainer"><div tabindex="-1" class="group TyagGW_tableWrapper flex flex-col-reverse w-fit">
Optimizer | Description
-- | --
SGD | Basic gradient descent
Adam | Most commonly used
RMSprop | Adaptive learning

</div></div>
<p data-start="3260" data-end="3268">Example:</p><!--EndFragment-->
</body>
</html>
```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```
## 🔁 The Full Training Loop

This is the heart of PyTorch.
```python
for epoch in range(epochs):

    # Forward pass
    predictions = model(x)

    # Compute loss
    loss = loss_fn(predictions, y)

    # Clear old gradients
    optimizer.zero_grad()

    # Backward pass
    loss.backward()

    # Update weights
    optimizer.step()
```

## 📊 Data Handling in PyTorch

Large datasets are handled using:

* Dataset

* DataLoader

Example:
```python
from torch.utils.data import DataLoader, TensorDataset

dataset = TensorDataset(x, y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

for batch_x, batch_y in loader:
    predictions = model(batch_x)
```
Batching improves performance and stability.
## 🖼 PyTorch for Images (CNN Example)
```python
cnn = nn.Sequential(
    nn.Conv2d(3, 16, kernel_size=3),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(16*15*15, 10)
)
```
Used in:

* Image classification

* Object detection

* Medical imaging

## 🔤 PyTorch for Text (NLP)

Common tools:

* nn.Embedding

* nn.LSTM

* Transformers (via HuggingFace)

Example:
```python
embedding = nn.Embedding(num_embeddings=10000, embedding_dim=128)
```

## ⚡ GPU Acceleration

Move model and data to GPU:
```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
x = x.to(device)
```
GPU = massive speed improvement for large models.

## 🧠 Dynamic Computation Graph

Unlike TensorFlow (old versions), PyTorch uses a dynamic graph.

This means:

* The graph is built as code runs

* Easier debugging

* Feels like normal Python

## 📦 Saving and Loading Models
Save model
```python
torch.save(model.state_dict(), "model.pth")
```
Load model
```python
model.load_state_dict(torch.load("model.pth"))
model.eval()
```
## 🧪 Evaluation Mode
```python
model.eval()

with torch.no_grad():
    predictions = model(x)
```
Prevents gradient tracking during testing.

## 📈 Common Use Cases

* Image classification

* Speech recognition

* Large Language Models (LLMs)

* Reinforcement learning

* Research prototyping

## 🗺 Learning Path

Beginner → Intermediate → Advanced

Beginner

* Tensors

* Autograd

* Linear models

* Training loop

Intermediate

* CNNs

* LSTMs

* Custom datasets

* Model saving/loading

Advanced

* Transformers

* Distributed training

* Mixed precision

* Deployment

## 🎯 Why Researchers Love PyTorch

* Pythonic and clean

* Easy debugging

* Strong community

* Works well with NumPy, Matplotlib, Pandas

* HuggingFace & modern AI tools built on it

## 🏀 Final Intuition

Training a neural network is like:

Practice → Measure Mistake → Adjust → Repeat

PyTorch automates the math and gives you the tools to build powerful AI systems.
