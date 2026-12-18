import torch
from gat import GAT, GATConv

# Path graph 0-1-2 (undirected), plus an isolated node 3.
edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

torch.manual_seed(0)
x = torch.randn(4, 8)

# Concatenated heads widen the output; averaged heads keep out_dim.
conv = GATConv(8, 4, heads=3, concat=True)
assert conv(x, edge_index).shape == (4, 12)
conv = GATConv(8, 4, heads=3, concat=False)
assert conv(x, edge_index).shape == (4, 4)

# Attention weights sum to 1 over each node's incoming edges (self-loop
# included), separately for every head.
conv = GATConv(8, 4, heads=3)
out, (edges_with_loops, alpha) = conv(x, edge_index,
                                      return_attention_weights=True)
assert alpha.shape == (edges_with_loops.size(1), 3)
sums = torch.zeros(4, 3)
sums.index_add_(0, edges_with_loops[1], alpha)
assert torch.allclose(sums, torch.ones(4, 3), atol=1e-6)

# With identity weights and a zero attention vector every score is 0, so
# attention is uniform: node 1 averages itself and its two neighbours, and
# the isolated node 3 (only its self-loop) keeps its own features.
conv = GATConv(4, 4, heads=1, concat=False)
with torch.no_grad():
    conv.lin.weight.copy_(torch.eye(4))
    conv.att_src.zero_()
    conv.att_dst.zero_()
    conv.bias.zero_()
x = torch.randn(4, 4)
out = conv(x, edge_index)
assert torch.allclose(out[1], x[[0, 1, 2]].mean(dim=0), atol=1e-6)
assert torch.allclose(out[3], x[3], atol=1e-6)

# Attention actually discriminates: a large attention vector makes the
# weights non-uniform (unlike the zero-vector case above).
conv = GATConv(4, 4, heads=1, concat=False)
with torch.no_grad():
    conv.lin.weight.copy_(torch.eye(4))
    conv.att_src.fill_(10.0)
    conv.att_dst.zero_()
    conv.bias.zero_()
x_att = torch.tensor([[1.0, 0, 0, 0], [0.0, 0, 0, 0],
                      [-1.0, 0, 0, 0], [0.0, 0, 0, 0]])
_, (edges_with_loops, alpha) = conv(x_att, edge_index,
                                    return_attention_weights=True)
incoming_to_1 = alpha[edges_with_loops[1] == 1]
assert incoming_to_1.max() > 0.5  # one neighbour dominates

model = GAT(8, 4, 3, heads=2)
logits = model(torch.randn(4, 8), edge_index)
assert logits.shape == (4, 3)
loss = logits.sum()
loss.backward()  # gradients flow
print("GAT tests passed")
