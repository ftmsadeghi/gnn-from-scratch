"""Message passing from scratch.

Every GNN layer follows the same three steps:

1. **Message**  - each node builds a message from its features.
2. **Aggregate** - messages arriving at a node are combined
   (sum / mean / max over its neighbours).
3. **Update**   - the node mixes the aggregated message with its
   own features to produce the next representation.

Graphs are given in the usual edge-list format: ``edge_index`` is a
``(2, E)`` tensor where column ``e`` is the directed edge
``edge_index[0, e] -> edge_index[1, e]`` (source -> target).
"""

import torch
from torch import Tensor


def add_self_loops(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Return edge_index with a self-loop added for every node."""
    loops = torch.arange(num_nodes, device=edge_index.device)
    loops = loops.unsqueeze(0).repeat(2, 1)
    return torch.cat([edge_index, loops], dim=1)


def aggregate(x: Tensor, edge_index: Tensor, aggr: str = "mean") -> Tensor:
    """Aggregate neighbour features into each node.

    Args:
        x: node features, shape (N, F).
        edge_index: directed edges, shape (2, E), source -> target.
        aggr: "sum", "mean" or "max".

    Returns:
        Aggregated features, shape (N, F).
    """
    src, dst = edge_index[0], edge_index[1]
    messages = x[src]  # message of edge e is the source node's features
    out = torch.zeros_like(x)

    if aggr == "max":
        out.index_reduce_(0, dst, messages, "amax", include_self=False)
        # nodes with no incoming edges keep zeros instead of -inf
        out = torch.where(torch.isinf(out), torch.zeros_like(out), out)
        return out

    out.index_add_(0, dst, messages)
    if aggr == "sum":
        return out
    if aggr == "mean":
        degree = torch.zeros(x.size(0), device=x.device)
        degree.index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        return out / degree.clamp(min=1).unsqueeze(1)
    raise ValueError(f"unknown aggregation: {aggr}")


class MessagePassingLayer(torch.nn.Module):
    """One generic message-passing layer.

    h_v' = sigma( W_self h_v + W_neigh * AGG({h_u : u in N(v)}) )
    """

    def __init__(self, in_dim: int, out_dim: int, aggr: str = "mean"):
        super().__init__()
        self.aggr = aggr
        self.lin_self = torch.nn.Linear(in_dim, out_dim)
        self.lin_neigh = torch.nn.Linear(in_dim, out_dim)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        neigh = aggregate(x, edge_index, self.aggr)
        return torch.relu(self.lin_self(x) + self.lin_neigh(neigh))
