"""GraphSAGE (Hamilton, Ying & Leskovec, 2017), from scratch.

Unlike GCN, GraphSAGE keeps a node's own features separate from its
neighbours': it aggregates the neighbourhood, concatenates the result with
the node's own representation, and only then applies a linear map:

    h_v' = W · concat(h_v, AGG({h_u : u in N(v)}))

Because the aggregator only depends on the neighbourhood (not on node
identities), the same weights apply to unseen nodes and graphs — the model
is inductive. In the paper, neighbours are also *sampled* (a fixed number
per hop) to keep the computation bounded on large graphs; see
``sample_neighbors`` below.

Aggregators implemented here, as in the paper:
  - "mean": element-wise mean of neighbour features.
  - "pool": each neighbour passes through an MLP (linear + ReLU), then an
    element-wise max over the neighbourhood.
No dense adjacency is built: aggregation uses index_add_ / index_reduce_.
"""
import torch
import torch.nn as nn


def sample_neighbors(edge_index, num_nodes, num_samples, generator=None):
    """Sample at most ``num_samples`` incoming edges per node.

    Returns a new edge_index. Sampling with a fixed fan-out is what makes
    GraphSAGE scale: a node's receptive field grows as fan-out ** depth
    instead of with the full neighbourhood.
    """
    src, dst = edge_index
    # Random priority per edge; keep the smallest priorities within each dst.
    priority = torch.rand(edge_index.size(1), generator=generator,
                          device=edge_index.device)
    order = torch.argsort(dst * 2.0 + priority)  # group by dst, shuffle inside
    dst_sorted = dst[order]
    # Rank of each edge inside its dst group.
    ones = torch.ones_like(dst_sorted)
    starts = torch.zeros(num_nodes, dtype=torch.long, device=edge_index.device)
    starts.index_add_(0, dst_sorted, ones)
    starts = torch.cumsum(starts, 0) - starts  # first position of each group
    rank = torch.arange(edge_index.size(1), device=edge_index.device) - starts[dst_sorted]
    keep = order[rank < num_samples]
    return edge_index[:, keep]


class SAGEConv(nn.Module):
    """One GraphSAGE layer: concat(self, aggregate(neighbours)) -> linear."""

    def __init__(self, in_dim, out_dim, aggregator="mean", normalize=True):
        super().__init__()
        if aggregator not in ("mean", "pool"):
            raise ValueError(f"unknown aggregator: {aggregator}")
        self.aggregator = aggregator
        self.normalize = normalize
        self.lin = nn.Linear(2 * in_dim, out_dim)
        if aggregator == "pool":
            self.pool_mlp = nn.Linear(in_dim, in_dim)

    def _aggregate(self, x, edge_index):
        src, dst = edge_index
        if self.aggregator == "pool":
            msg = torch.relu(self.pool_mlp(x[src]))
            out = torch.full_like(x, float("-inf"))
            out.index_reduce_(0, dst, msg, "amax", include_self=False)
            # Nodes without neighbours get a zero aggregate, not -inf.
            return torch.where(torch.isinf(out), torch.zeros_like(out), out)
        # Mean aggregator.
        out = torch.zeros_like(x)
        out.index_add_(0, dst, x[src])
        deg = torch.zeros(x.size(0), device=x.device)
        deg.index_add_(0, dst, torch.ones(edge_index.size(1), device=x.device))
        return out / deg.clamp(min=1).unsqueeze(1)

    def forward(self, x, edge_index):
        neigh = self._aggregate(x, edge_index)
        out = self.lin(torch.cat([x, neigh], dim=1))
        if self.normalize:  # L2-normalise, as in the paper
            out = nn.functional.normalize(out, p=2, dim=1)
        return out


class GraphSAGE(nn.Module):
    """Two-layer GraphSAGE for node classification."""

    def __init__(self, in_dim, hidden_dim, out_dim, aggregator="mean",
                 dropout=0.5):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim, aggregator)
        self.conv2 = SAGEConv(hidden_dim, out_dim, aggregator, normalize=False)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)
