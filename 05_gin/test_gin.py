import torch
from gin import GIN, GINConv, global_sum_pool

# Path graph 0-1-2 (undirected), plus an isolated node 3.
edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

torch.manual_seed(0)
x = torch.randn(4, 8)

# Output shape: the MLP maps in_dim -> hidden_dim (or out_dim if given).
conv = GINConv(8, 16)
assert conv(x, edge_index).shape == (4, 16)
conv = GINConv(8, 16, out_dim=4)
assert conv(x, edge_index).shape == (4, 4)

# With an identity one-layer MLP and eps = 0 the layer is exactly
# h_v + sum of neighbours: node 1 sees all three path nodes, and the
# isolated node 3 keeps its own features.
conv = GINConv(4, 4, num_mlp_layers=1, eps=0.0, train_eps=False)
with torch.no_grad():
    conv.mlp[0].weight.copy_(torch.eye(4))
    conv.mlp[0].bias.zero_()
x = torch.randn(4, 4)
out = conv(x, edge_index)
assert torch.allclose(out[1], x[0] + x[1] + x[2], atol=1e-6)
assert torch.allclose(out[3], x[3], atol=1e-6)

# eps weights the centre node: eps = 1 doubles its contribution.
conv = GINConv(4, 4, num_mlp_layers=1, eps=1.0, train_eps=False)
with torch.no_grad():
    conv.mlp[0].weight.copy_(torch.eye(4))
    conv.mlp[0].bias.zero_()
out = conv(x, edge_index)
assert torch.allclose(out[1], 2 * x[1] + x[0] + x[2], atol=1e-6)
assert torch.allclose(out[3], 2 * x[3], atol=1e-6)

# Sum aggregation distinguishes multisets that mean pooling cannot:
# a centre node with neighbours {a, a} vs {a} must give different
# outputs (this is the core of GIN's WL-level expressiveness).
a = torch.tensor([1.0, 0.0])
centre = torch.zeros(1, 2)
conv = GINConv(2, 2, num_mlp_layers=1, eps=0.0, train_eps=False)
with torch.no_grad():
    conv.mlp[0].weight.copy_(torch.eye(2))
    conv.mlp[0].bias.zero_()
two = conv(torch.cat([centre, a.unsqueeze(0), a.unsqueeze(0)]),
           torch.tensor([[1, 2], [0, 0]]))
one = conv(torch.cat([centre, a.unsqueeze(0)]),
           torch.tensor([[1], [0]]))
assert torch.allclose(two[0], 2 * a, atol=1e-6)
assert torch.allclose(one[0], a, atol=1e-6)
assert not torch.allclose(two[0], one[0])

# eps is learnable by default and receives gradients.
conv = GINConv(4, 4)
assert isinstance(conv.eps, torch.nn.Parameter)
conv(torch.randn(4, 4), edge_index).sum().backward()
assert conv.eps.grad is not None

# Sum readout pools per graph and is permutation invariant.
x = torch.randn(5, 3)
batch = torch.tensor([0, 0, 0, 1, 1])
pooled = global_sum_pool(x, batch)
assert pooled.shape == (2, 3)
assert torch.allclose(pooled[0], x[:3].sum(dim=0), atol=1e-6)
perm = torch.tensor([2, 0, 1, 4, 3])
assert torch.allclose(global_sum_pool(x[perm], batch[perm]), pooled,
                      atol=1e-6)

# Full model: two graphs in one batch -> one logit row per graph.
model = GIN(8, 16, 3, num_layers=2)
model.eval()
logits = model(torch.randn(5, 8),
               torch.tensor([[0, 1, 1, 2, 3, 4], [1, 0, 2, 1, 4, 3]]),
               batch)
assert logits.shape == (2, 3)
# Without a batch vector everything is one graph.
assert model(torch.randn(4, 8), edge_index).shape == (1, 3)
loss = logits.sum()
loss.backward()  # gradients flow
print("GIN tests passed")
