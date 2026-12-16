import torch
from gcn import GCN, GCNConv, gcn_norm

# Path graph 0-1-2 (undirected), plus an isolated node 3.
edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
ei, w = gcn_norm(edge_index, 4)
assert ei.size(1) == 8  # 4 edges + 4 self-loops
# Node 1 has degree 3 with self-loop; node 0 degree 2 -> w(0->1)=1/sqrt(6)
assert abs(w[0].item() - 6 ** -0.5) < 1e-6

torch.manual_seed(0)
x = torch.randn(4, 8)
conv = GCNConv(8, 16)
assert conv(x, edge_index).shape == (4, 16)

model = GCN(8, 16, 3)
logits = model(x, edge_index)
assert logits.shape == (4, 3)
loss = logits.sum()
loss.backward()  # gradients flow
print("GCN tests passed")
