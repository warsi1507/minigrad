
import random
from typing import List, Union
from baby_torch.minigrad import Value

class Module:
    """Base class for all neural network modules."""

    def zero_grad(self) -> None:
        """Set gradients of all parameters to zero."""
        for p in self.parameters():
            p.grad = 0.0

    def step(self, learning_rate: float) -> None:
        """Update parameters by one step of gradient descent."""
        for p in self.parameters():
            p.data -= learning_rate * p.grad

    def parameters(self) -> List[Value]:
        """Return list of all parameters (to override in subclasses)."""
        return []

class Neuron(Module):
    """A single neuron with optional activation."""

    def __init__(self, n_in: int, activation: str = 'ReLU') -> None:
        super().__init__()
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x: List[Value]) -> Value:
        assert len(x) == len(self.w), f"Input dimension {len(x)} does not match weights {len(self.w)}"
        
        act = self.b
        for wi, xi in zip(self.w, x):
            act += wi * xi
        
        # Apply activation
        if self.activation == 'Linear':
            return act
        elif self.activation == 'ReLU':
            return act.relu()
        elif self.activation == 'Tanh':
            return act.tanh()
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")

    def parameters(self) -> List[Value]:
        return self.w + [self.b]

    def __repr__(self) -> str:
        return f"Neuron(n_in={len(self.w)}, activation={self.activation})"


class Layer(Module):
    """A layer of neurons."""

    def __init__(self, n_in: int, n_out: int, activation: str = 'ReLU') -> None:
        super().__init__()
        self.neurons = [Neuron(n_in, activation) for _ in range(n_out)]

    def __call__(self, x: List[Value]) -> Union[List[Value], Value]:
        outs = [neuron(x) for neuron in self.neurons]
        if len(outs) == 1:
            return outs[0]
        return outs

    def parameters(self) -> List[Value]:
        params = []
        for neuron in self.neurons:
            params.extend(neuron.parameters())
        return params

    def __repr__(self) -> str:
        return f"Layer(n_out={len(self.neurons)}, [{', '.join(str(n) for n in self.neurons)}])"


class MLP(Module):
    """Multi-layer perceptron."""

    def __init__(self, n_in: int, layers: List[int]) -> None:
        """layers: list of number of neurons per layer
           last element is output layer size."""
        super().__init__()
        sz = [n_in] + layers
        self.layers = []
        for i in range(len(layers)):
            activation = 'ReLU' if i != len(layers) - 1 else 'Linear'
            self.layers.append(Layer(sz[i], sz[i + 1], activation=activation))

    def __call__(self, x: List[float]) -> Union[List[Value], Value]:
        values = [xi if isinstance(xi, Value) else Value(float(xi)) for xi in x]
        out = values
        for layer in self.layers:
            out = layer(out)
            if not isinstance(out, list):
                out = [out]
        return out[0] if len(out) == 1 else out

    def parameters(self) -> List[Value]:
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def __repr__(self) -> str:
        return f"MLP(layers=[{', '.join(str(layer) for layer in self.layers)}])"