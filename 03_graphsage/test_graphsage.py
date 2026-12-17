import torch
from graphsage import GraphSAGE, SAGEConv, sample_neighbors

# Path graph 0-1-2 (undirected), plus an isolated node 3.
edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

# Neighbour sampling caps the fan-out per node.
star = torch.tensor([[1, 2, 3, 4], [0, 0, 0, 0]])  # node 0 has 4 neighbours
sampled = sample_neighbors(star, num_nodes=5, num_samples=2)
assert sampled.size(1) == 2
assert (sampled[1] == 0).all()
# Asking for more samples than neighbours keeps every edge.
assert sample_neighbors(edge_index, 4, 10).size(1) == 4

torch.manual_seed(0)
x = torch.randn(4, 8)
for aggregator in ("mean", "pool"):
    conv = SAGEConv(8, 16, aggregator=aggregator)
    out = conv(x, edge_index)
    assert out.shape == (4, 16)
    # Rows are L2-normalised (also for the isolated node 3).
    assert torch.allclose(out.norm(dim=1), torch.ones(4), atol=1e-5)

# Self and neighbour features are kept separate: with zero neighbour input
# the output still depends on the node's own features.
conv = SAGEConv(4, 4, normalize=False)
with torch.no_grad():
    conv.lin.weight.zero_()
    conv.lin.weight[:, :4] = torch.eye(4)  # read only the "self" half
    conv.lin.bias.zero_()
x = torch.randn(4, 4)
assert torch.allclose(conv(x, edge_index), x, atol=1e-6)

model = GraphSAGE(8, 16, 3)
logits = model(torch.randn(4, 8), edge_index)
assert logits.shape == (4, 3)
loss = logits.sum()
loss.backward()  # gradients flow
print("GraphSAGE tests passed")
