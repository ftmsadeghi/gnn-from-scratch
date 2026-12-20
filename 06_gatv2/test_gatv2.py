import torch
from gatv2 import GATv2, GATv2Conv

# Path graph 0-1-2 (undirected), plus an isolated node 3.
edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

torch.manual_seed(0)
x = torch.randn(4, 8)

# Concatenated heads widen the output; averaged heads keep out_dim.
conv = GATv2Conv(8, 4, heads=3, concat=True)
assert conv(x, edge_index).shape == (4, 12)
conv = GATv2Conv(8, 4, heads=3, concat=False)
assert conv(x, edge_index).shape == (4, 4)

# Attention weights sum to 1 over each node's incoming edges (self-loop
# included), separately for every head.
conv = GATv2Conv(8, 4, heads=3)
out, (edges_with_loops, alpha) = conv(x, edge_index,
                                      return_attention_weights=True)
assert alpha.shape == (edges_with_loops.size(1), 3)
sums = torch.zeros(4, 3)
sums.index_add_(0, edges_with_loops[1], alpha)
assert torch.allclose(sums, torch.ones(4, 3), atol=1e-6)

# With identity maps and a zero attention vector every score is 0, so
# attention is uniform: node 1 averages itself and its two neighbours,
# and the isolated node 3 (only its self-loop) keeps its own features.
conv = GATv2Conv(4, 4, heads=1, concat=False)
with torch.no_grad():
    conv.lin_dst.weight.copy_(torch.eye(4))
    conv.lin_src.weight.copy_(torch.eye(4))
    conv.att.zero_()
    conv.bias.zero_()
x = torch.randn(4, 4)
out = conv(x, edge_index)
assert torch.allclose(out[1], x[[0, 1, 2]].mean(dim=0), atol=1e-6)
assert torch.allclose(out[3], x[3], atol=1e-6)

# The point of GATv2: dynamic attention. Two query nodes (0 and 1) both
# attend to the same two sources (2 and 3), yet rank them in opposite
# orders -- impossible for GAT, whose neighbour ranking is the same for
# every query. With identity maps and att = [1, 1] the scores are
#   query 0 = [0, -10]:  e(0, 2) = 0    > e(0, 3) = -1.6
#   query 1 = [-10, 0]:  e(1, 2) = -1.6 < e(1, 3) = 0
conv = GATv2Conv(2, 2, heads=1, concat=False, add_self_loops=False)
with torch.no_grad():
    conv.lin_dst.weight.copy_(torch.eye(2))
    conv.lin_src.weight.copy_(torch.eye(2))
    conv.att.fill_(1.0)
    conv.bias.zero_()
x = torch.tensor([[0.0, -10.0], [-10.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
edges = torch.tensor([[2, 3, 2, 3], [0, 0, 1, 1]])  # sources -> queries
_, (_, alpha) = conv(x, edges, return_attention_weights=True)
alpha = alpha.squeeze(1)
assert alpha[0] > alpha[1]  # query 0 prefers source 2
assert alpha[3] > alpha[2]  # query 1 prefers source 3: ranking flipped

# share_weights ties the target and source maps into one.
conv = GATv2Conv(4, 4, share_weights=True)
assert conv.lin_dst is conv.lin_src

model = GATv2(8, 4, 3, heads=2)
logits = model(torch.randn(4, 8), edge_index)
assert logits.shape == (4, 3)
loss = logits.sum()
loss.backward()  # gradients flow
print("GATv2 tests passed")
