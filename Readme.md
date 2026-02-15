# Minigrad

A minimal autograd engine and neural network library in pure Python—inspired by [micrograd](https://github.com/karpathy/micrograd) and PyTorch. Built for learning how backpropagation and automatic differentiation work under the hood.

## Features

- **Scalar autograd** — `Value` objects track a computation graph and support `.backward()` for gradients
- **Operations** — `+`, `-`, `*`, `/`, `**`, `exp`, `relu`, `tanh`
- **Neural network building blocks** — `Neuron`, `Layer`, and `MLP` (multi-layer perceptron) with ReLU/Tanh/Linear activations
- **Computation graph inspection** — `trace(root)` to collect nodes and edges for visualization

## Project structure

```
Minigrad/
├── baby_torch/
│   ├── __init__.py
│   ├── minigrad.py   # Value class and autograd
│   └── nn.py         # Module, Neuron, Layer, MLP
├── example.ipynb     # Binary classification (make_moons) with MLP
├── main.ipynb        # Intro to autograd and numerical derivatives
├── requirements.txt
└── Readme.md
```

## Setup

```bash
pip install -r requirements.txt
```

Main dependencies: Python 3.x, NumPy, matplotlib, scikit-learn (for the example notebook).

## Quick start

### Autograd with `Value`

```python
from baby_torch.minigrad import Value

a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)
d = a * b + c   # d = 2*(-3) + 10 = 4

d.backward()
print(a.grad, b.grad, c.grad)  # gradients w.r.t. d
```

### Train a small MLP

```python
from baby_torch.nn import MLP

# 2 inputs, hidden layer of 16, output 1
model = MLP(2, [16, 1])

# Forward pass (e.g. one sample)
out = model([x1, x2])
loss = (out - target) ** 2
loss.backward()

# Gradient descent step
model.zero_grad()  # if needed before next backward
model.step(learning_rate=0.01)
```

### Example notebook

`example.ipynb` trains an MLP on the **make_moons** dataset (scikit-learn) for binary classification, using only `baby_torch` for the forward pass, loss, and backward pass.

## License

Use and modify as you like.
