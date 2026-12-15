# Deep Learning

A neural network stacks layers `h = activation(W x + b)`. Training repeats:

1. **Forward pass**: compute predictions.
2. **Loss**: e.g. cross-entropy for classes, MSE for numbers.
3. **Backward pass**: the chain rule gives the gradient of the loss for every weight.
4. **Update**: `w -= learning_rate * gradient` (or Adam).

| Piece | Common choice |
| --- | --- |
| Hidden activation | ReLU (`max(0, x)`) |
| Output | sigmoid (binary), softmax (many classes) |
| Regularisation | dropout, weight decay, early stopping |

The files here build a perceptron and a two-layer network in NumPy, so every gradient is visible.
The same network in PyTorch:

```python
import torch, torch.nn as nn
model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
opt = torch.optim.Adam(model.parameters(), lr=0.05)
loss_fn = nn.BCEWithLogitsLoss()
for epoch in range(2000):
    opt.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()   # autograd does the chain rule for us
    opt.step()
```
