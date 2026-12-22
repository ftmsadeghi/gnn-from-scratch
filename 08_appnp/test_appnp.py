import torch
from appnp import APPNP, ppnp_exact, propagate

# Path graph 0-1-2 (undirected), plus an isolated node 3.
edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

torch.manual_seed(0)
x = torch.randn(4, 8)

# Output shape, for a few values of alpha and k.
for alpha, k in ((0.1, 10), (0.2, 5), (1.0, 10), (0.1, 0)):
    model = APPNP(8, 16, 3, alpha=alpha, k=k)
    assert model(x, edge_index).shape == (4, 3)

# alpha = 1 teleports at every step and k = 0 never propagates:
# either way the graph is ignored and the model is a plain MLP.
for alpha, k in ((1.0, 10), (0.1, 0)):
    model = APPNP(8, 16, 3, alpha=alpha, k=k)
    model.eval()
    assert torch.allclose(model(x, edge_index), model.predict(x), atol=1e-6)
h = torch.randn(4, 4)
assert torch.allclose(propagate(h, edge_index, alpha=1.0, k=10), h, atol=1e-6)
assert torch.allclose(propagate(h, edge_index, alpha=0.1, k=0), h, atol=1e-6)

# One propagation step by hand. Degrees with self-loops are
# d = [2, 3, 2, 1], so node 1 first averages
#   h0/sqrt(3*2) + h1/3 + h2/sqrt(3*2),
# then keeps an alpha share of its own prediction. The isolated
# node 3 only ever sees itself, so it is unchanged.
alpha = 0.1
out = propagate(h, edge_index, alpha=alpha, k=1)
averaged = h[0] / 6**0.5 + h[1] / 3 + h[2] / 6**0.5
expected = (1 - alpha) * averaged + alpha * h[1]
assert torch.allclose(out[1], expected, atol=1e-6)
assert torch.allclose(out[3], h[3], atol=1e-6)

# Power iteration converges to the exact PPNP solution: more steps
# get monotonically closer, and 100 steps match the closed form.
exact = ppnp_exact(h, edge_index, alpha=alpha)
errors = [(propagate(h, edge_index, alpha=alpha, k=k) - exact).abs().max().item()
          for k in (1, 5, 10, 100)]
assert errors == sorted(errors, reverse=True)
assert errors[-1] < 1e-5

# Teleporting keeps influence local even after very many steps --
# the point of the method. Starting from a single node's signal,
# that node retains a large share of it while a node two hops away
# receives much less (compare SGC in section 07, where repeated
# propagation washes the signal out).
h = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
out = propagate(h, edge_index, alpha=0.1, k=100)
assert out[0].item() > 0.3
assert out[0].item() > out[1].item() > out[2].item()  # decays with distance
assert out[2].item() < 0.6 * out[0].item()
assert out[3].item() == 0.0  # isolated: nothing reaches it

# A larger alpha means a shorter reach: node 2 hears less from
# node 0 when the walk restarts more often.
far_small_alpha = propagate(h, edge_index, alpha=0.05, k=50)[2].item()
far_large_alpha = propagate(h, edge_index, alpha=0.5, k=50)[2].item()
assert far_large_alpha < far_small_alpha

# Invalid hyperparameters are rejected.
for alpha, k in ((0.0, 10), (1.5, 10), (0.1, -1)):
    try:
        APPNP(8, 16, 3, alpha=alpha, k=k)
        raise AssertionError(f"expected ValueError for alpha={alpha}, k={k}")
    except ValueError:
        pass

model = APPNP(8, 16, 3, alpha=0.1, k=10)
logits = model(torch.randn(4, 8), edge_index)
loss = logits.sum()
loss.backward()  # gradients flow through propagation into the MLP
assert model.lin1.weight.grad is not None
assert model.lin2.weight.grad is not None
print("APPNP tests passed")
