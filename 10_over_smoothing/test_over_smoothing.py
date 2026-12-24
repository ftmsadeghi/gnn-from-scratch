import torch
from over_smoothing import (DeepGCN, PairNorm, dirichlet_energy,
                            mean_cosine_similarity, propagation_history)

# Cycle graph 0-1-2-...-7-0 (undirected): every node has the same
# degree, so the over-smoothed limit really is one shared vector.
n = 8
edges = [(i, (i + 1) % n) for i in range(n)]
edges += [(v, u) for u, v in edges]
edge_index = torch.tensor(edges).t()

torch.manual_seed(0)
x = torch.randn(n, 4)

# Plain repeated propagation only ever smooths: the Dirichlet energy
# decreases at every step and is essentially gone after 50 steps,
# while the pairwise cosine similarity climbs to (nearly) 1 -- the
# representations have collapsed onto each other.
history = propagation_history(x, edge_index, steps=50)
energies = [dirichlet_energy(h, edge_index).item() for h in history]
assert all(later < earlier
           for earlier, later in zip(energies, energies[1:]))
assert energies[-1] < energies[0] * 1e-6
assert mean_cosine_similarity(history[-1]).item() > 0.99
assert mean_cosine_similarity(x).item() < 0.9

# Zero steps returns the input untouched, and alpha = 1 (full initial
# residual) never leaves it either.
assert torch.allclose(propagation_history(x, edge_index, steps=0)[0], x)
history = propagation_history(x, edge_index, steps=10, alpha=1.0)
assert torch.allclose(history[-1], x, atol=1e-6)

# The initial-residual fix: with alpha = 0.2 the energy after 50
# steps is still a healthy fraction of where it started, instead of
# collapsing to zero -- each node keeps a share of its own input.
history = propagation_history(x, edge_index, steps=50, alpha=0.2)
energy = dirichlet_energy(history[-1], edge_index).item()
assert energy > energies[0] * 0.01
assert mean_cosine_similarity(history[-1]).item() < 0.99

# Dirichlet energy by hand on a path 0-1-2 plus an isolated node 3.
# Degrees with self-loops are d = [2, 3, 2, 1]; constant rows scaled
# by sqrt(d) are exactly the zero-energy configurations, and the
# isolated node never contributes.
path_edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
deg = torch.tensor([2.0, 3.0, 2.0, 1.0])
constant = deg.sqrt().unsqueeze(1) * torch.tensor([[1.0, -2.0]])
assert dirichlet_energy(constant, path_edges).item() < 1e-6
signal = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
# Only edge 0-1 contributes: 1/2 * 2 * (1/sqrt(2) - 0)^2 = 1/2.
assert abs(dirichlet_energy(signal, path_edges).item() - 0.5) < 1e-6
# The isolated node keeps exactly its own features under propagation.
history = propagation_history(signal, path_edges, steps=5)
assert history[-1][3].item() == 0.0

# PairNorm centres the rows and pins the mean squared row norm to
# scale**2, however collapsed (or spread out) the input was; a
# constant input has no differences to preserve and maps to zeros.
for scale in (1.0, 2.0):
    out = PairNorm(scale=scale)(x * 0.001)
    assert torch.allclose(out.mean(dim=0), torch.zeros(4), atol=1e-6)
    mean_sq_norm = (out * out).sum(dim=1).mean().item()
    assert abs(mean_sq_norm - scale**2) < 1e-4
assert torch.allclose(PairNorm()(torch.ones(5, 3)), torch.zeros(5, 3),
                      atol=1e-6)

# DeepGCN output shapes, plain and with each fix switched on.
for kwargs in ({}, {"alpha": 0.2}, {"pair_norm": True},
               {"alpha": 0.2, "pair_norm": True}):
    model = DeepGCN(4, 16, 3, num_layers=16, **kwargs)
    model.eval()
    assert model(x, edge_index).shape == (n, 3)

# The fixes really do keep a deep model's hidden representations
# apart: after 16 layers the plain model's energy is a small
# fraction of the initial-residual model's.
torch.manual_seed(0)
plain = DeepGCN(4, 16, 3, num_layers=16)
torch.manual_seed(0)
fixed = DeepGCN(4, 16, 3, num_layers=16, alpha=0.2)
plain.eval()
fixed.eval()
with torch.no_grad():
    plain_energy = dirichlet_energy(plain.hidden(x, edge_index),
                                    edge_index).item()
    fixed_energy = dirichlet_energy(fixed.hidden(x, edge_index),
                                     edge_index).item()
assert fixed_energy > plain_energy

# Invalid hyperparameters are rejected.
for make in (lambda: propagation_history(x, edge_index, steps=-1),
             lambda: propagation_history(x, edge_index, steps=1,
                                         alpha=1.5),
             lambda: PairNorm(scale=0.0),
             lambda: DeepGCN(4, 16, 3, num_layers=0),
             lambda: DeepGCN(4, 16, 3, alpha=-0.1)):
    try:
        make()
        raise AssertionError("expected ValueError")
    except ValueError:
        pass

model = DeepGCN(4, 16, 3, num_layers=8, alpha=0.2, pair_norm=True)
loss = model(x, edge_index).sum()
loss.backward()  # gradients flow through every deep layer
assert model.input_lin.weight.grad is not None
assert model.layers[-1].weight.grad is not None
print("Over-smoothing tests passed")
