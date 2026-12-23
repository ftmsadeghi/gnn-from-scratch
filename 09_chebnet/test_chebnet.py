import torch
from chebnet import ChebConv, ChebNet, chebyshev_terms, scaled_laplacian_apply

# Path graph 0-1-2 (undirected), plus an isolated node 3.
edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

torch.manual_seed(0)
x = torch.randn(4, 8)

# Output shape, for a few values of K.
for k in (1, 2, 3, 5):
    model = ChebNet(8, 16, 3, k=k)
    assert model(x, edge_index).shape == (4, 3)

# K = 1 keeps only T_0 = I: the graph is ignored and the layer is a
# plain linear map, whatever the edges are.
conv = ChebConv(8, 4, k=1)
empty_edges = torch.empty(2, 0, dtype=torch.long)
assert torch.allclose(conv(x, edge_index), conv(x, empty_edges), atol=1e-6)
assert torch.allclose(conv(x, edge_index),
                      x @ conv.weight[0] + conv.bias, atol=1e-6)

# With lambda_max = 2 the scaled Laplacian is L_tilde = L - I = -S,
# where S = D^{-1/2} A D^{-1/2}. Degrees are d = [1, 2, 1, 0], so
# node 1 sees -(x0/sqrt(2) + x2/sqrt(2)) and the isolated node 3,
# whose row of S is zero, sees exactly 0.
out = scaled_laplacian_apply(x, edge_index, lambda_max=2.0)
assert torch.allclose(out[1], -(x[0] + x[2]) / 2**0.5, atol=1e-6)
assert torch.allclose(out[0], -x[1] / 2**0.5, atol=1e-6)
assert torch.allclose(out[3], torch.zeros(8), atol=1e-6)

# The recurrence matches dense matrix powers of L_tilde, for a
# lambda_max other than 2 as well. Build L densely by hand:
# L = I - S with the weights above.
s = torch.zeros(4, 4)
deg = torch.tensor([1.0, 2.0, 1.0, 0.0])
deg_inv_sqrt = torch.where(deg > 0, deg.pow(-0.5), torch.zeros(4))
for src, dst in edge_index.t().tolist():
    s[dst, src] = deg_inv_sqrt[src] * deg_inv_sqrt[dst]
laplacian = torch.eye(4) - s
for lambda_max in (2.0, 1.5):
    l_tilde = 2.0 / lambda_max * laplacian - torch.eye(4)
    terms = chebyshev_terms(x, edge_index, k=4, lambda_max=lambda_max)
    # T_0 = I, T_1 = L_tilde, T_2 = 2 L_tilde^2 - I,
    # T_3 = 4 L_tilde^3 - 3 L_tilde.
    expected = [
        x,
        l_tilde @ x,
        (2 * l_tilde @ l_tilde - torch.eye(4)) @ x,
        (4 * l_tilde @ l_tilde @ l_tilde - 3 * l_tilde) @ x,
    ]
    for term, want in zip(terms, expected):
        assert torch.allclose(term, want, atol=1e-5)

# A ChebConv layer is exactly sum_k T_k(L_tilde) X Theta_k + bias.
conv = ChebConv(8, 4, k=3)
terms = chebyshev_terms(x, edge_index, k=3)
expected = conv.bias + sum(term @ theta
                           for term, theta in zip(terms, conv.weight))
assert torch.allclose(conv(x, edge_index), expected, atol=1e-6)

# The filter is exactly (K - 1)-hop localised -- the point of the
# polynomial parametrisation. Put a signal on node 0 only: with
# K = 2 (degree 1) node 2, two hops away, cannot hear it; with
# K = 3 (degree 2) it can. The isolated node never hears anything.
signal = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
for k, reaches_node_2 in ((1, False), (2, False), (3, True)):
    conv = ChebConv(1, 1, k=k)
    with torch.no_grad():
        conv.weight.fill_(1.0)
        conv.bias.zero_()
    out = conv(signal, edge_index)
    assert (abs(out[2].item()) > 1e-6) == reaches_node_2
    assert out[3].item() == 0.0

# Invalid hyperparameters are rejected.
for k, lambda_max in ((0, 2.0), (3, 0.0), (3, -1.0)):
    try:
        ChebConv(8, 4, k=k, lambda_max=lambda_max)
        raise AssertionError(
            f"expected ValueError for K={k}, lambda_max={lambda_max}")
    except ValueError:
        pass

model = ChebNet(8, 16, 3, k=3)
logits = model(torch.randn(4, 8), edge_index)
loss = logits.sum()
loss.backward()  # gradients flow into every Theta_k
assert model.conv1.weight.grad is not None
assert model.conv2.weight.grad is not None
print("ChebNet tests passed")
