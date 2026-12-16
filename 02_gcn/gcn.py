"""Graph Convolutional Network (Kipf & Welling, 2017), from scratch.

The layer computes  H' = D_hat^{-1/2} A_hat D_hat^{-1/2} H W,
where A_hat = A + I (self-loops) and D_hat is its degree matrix.
No dense adjacency is built: normalisation weights are computed per edge
and aggregation uses index_add_.
"""
import torch
import torch.nn as nn


def gcn_norm(edge_index, num_nodes):
    """Return edge_index with self-loops and symmetric-normalisation weights."""
    device = edge_index.device
    loops = torch.arange(num_nodes, device=device)
    loops = torch.stack([loops, loops])
    edge_index = torch.cat([edge_index, loops], dim=1)
    deg = torch.zeros(num_nodes, device=device)
    deg.index_add_(0, edge_index[1], torch.ones(edge_index.size(1), device=device))
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg == 0] = 0.0
    src, dst = edge_index
    weights = deg_inv_sqrt[src] * deg_inv_sqrt[dst]
    return edge_index, weights


class GCNConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x, edge_index):
        edge_index, w = gcn_norm(edge_index, x.size(0))
        x = self.lin(x)
        src, dst = edge_index
        out = torch.zeros_like(x)
        out.index_add_(0, dst, x[src] * w.unsqueeze(1))
        return out


class GCN(nn.Module):
    """Two-layer GCN for node classification."""

    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)
