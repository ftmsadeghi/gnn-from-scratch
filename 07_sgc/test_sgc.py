import torch
from sgc import SGC, propagate

# Path graph 0-1-2 (undirected), plus an isolated node 3.
edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

torch.manual_seed(0)
x = torch.randn(4, 8)

# Output shape, for a few values of K.
for k in (0, 1, 2, 5):
    assert SGC(8, 3, k=k)(x, edge_index).shape == (4, 3)

# K = 0 ignores the graph: SGC is plain logistic regression on X.
model = SGC(8, 3, k=0)
assert torch.allclose(model(x, edge_index), model.lin(x), atol=1e-6)
assert torch.allclose(propagate(x, edge_index, k=0), x)

# One propagation step by hand. Degrees with self-loops are
# d = [2, 3, 2, 1], so node 1 collects
#   x0/sqrt(3*2) + x1/3 + x2/sqrt(3*2),
# and the isolated node 3 keeps exactly its own features.
x = torch.randn(4, 4)
out = propagate(x, edge_index, k=1)
expected = x[0] / 6**0.5 + x[1] / 3 + x[2] / 6**0.5
assert torch.allclose(out[1], expected, atol=1e-6)
assert torch.allclose(out[3], x[3], atol=1e-6)

# Precomputing propagation and then classifying is the same model --
# this split is the whole computational point of SGC.
model = SGC(4, 3, k=2)
assert torch.allclose(model(x, edge_index),
                      model.forward_propagated(propagate(x, edge_index, k=2)),
                      atol=1e-6)

# More propagation really does smooth: after many steps the two ends of
# the path look far more alike than they started out.
x = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
gap_before = (x[0] - x[2]).abs().item()
smoothed = propagate(x, edge_index, k=10)
gap_after = (smoothed[0] - smoothed[2]).abs().item()
assert gap_after < gap_before / 10

# Negative K is rejected.
try:
    SGC(4, 3, k=-1)
    raise AssertionError("expected ValueError for k=-1")
except ValueError:
    pass

model = SGC(8, 3, k=2)
logits = model(torch.randn(4, 8), edge_index)
loss = logits.sum()
loss.backward()  # gradients flow (through the single weight matrix)
assert model.lin.weight.grad is not None
print("SGC tests passed")
