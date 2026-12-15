"""Sanity checks on a tiny hand-made graph: 0 -> 1, 2 -> 1, 1 -> 2."""

import torch

from message_passing import MessagePassingLayer, add_self_loops, aggregate

x = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]])
edge_index = torch.tensor([[0, 2, 1], [1, 1, 2]])

# node 1 receives from 0 and 2: mean = ([1,0] + [3,4]) / 2 = [2,2]
# node 2 receives from 1: [0,2]; node 0 receives nothing: [0,0]
mean = aggregate(x, edge_index, "mean")
assert torch.allclose(mean, torch.tensor([[0.0, 0.0], [2.0, 2.0], [0.0, 2.0]]))

total = aggregate(x, edge_index, "sum")
assert torch.allclose(total[1], torch.tensor([4.0, 4.0]))

mx = aggregate(x, edge_index, "max")
assert torch.allclose(mx[1], torch.tensor([3.0, 4.0]))

looped = add_self_loops(edge_index, num_nodes=3)
assert looped.shape[1] == edge_index.shape[1] + 3

layer = MessagePassingLayer(in_dim=2, out_dim=5)
out = layer(x, looped)
assert out.shape == (3, 5)

print("all message-passing checks passed")
