"""Graph Isomorphism Network (Xu et al., 2019), from scratch.

GIN asks how expressive a GNN can be. The Weisfeiler-Lehman (WL) graph
isomorphism test is an upper bound for message-passing GNNs, and GIN is
designed to be as powerful as WL. Two choices make that possible:

1. **Sum aggregation.** Mean/max pooling cannot distinguish some different
   neighbour multisets (e.g. {a, a} from {a}); sum can, because it keeps
   counts.
2. **An MLP update.** A single linear map is not injective in general;
   a multi-layer perceptron can approximate the injective function WL
   needs.

One layer computes

    h_v' = MLP( (1 + eps) * h_v + sum_{u in N(v)} h_u )

where ``eps`` is a learnable scalar that lets the model weight the centre
node differently from its neighbours. Note there is no degree
normalisation and no self-loop in the edge list: the centre node enters
through the ``(1 + eps)`` term, and neighbours are summed as they are.

GIN was proposed for graph classification, so the model below also pools
node embeddings into one graph embedding. ``batch`` assigns every node to
a graph (0, 1, ...), which lets several disconnected graphs be processed
as one big graph. The readout is a sum over each graph's nodes, again to
preserve counts.
"""
import torch
import torch.nn as nn


def mlp(in_dim, hidden_dim, out_dim, num_layers=2, dropout=0.0):
    """A small MLP with ReLU between layers, as used inside GINConv."""
    if num_layers < 1:
        raise ValueError("num_layers must be at least 1")
    dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
    layers = []
    for i in range(num_layers):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < num_layers - 1:
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class GINConv(nn.Module):
    """One GIN layer: sum neighbours, add (1 + eps) * centre, apply MLP."""

    def __init__(self, in_dim, hidden_dim, out_dim=None, num_mlp_layers=2,
                 eps=0.0, train_eps=True, dropout=0.0):
        super().__init__()
        out_dim = hidden_dim if out_dim is None else out_dim
        self.mlp = mlp(in_dim, hidden_dim, out_dim,
                       num_layers=num_mlp_layers, dropout=dropout)
        if train_eps:
            self.eps = nn.Parameter(torch.tensor(float(eps)))
        else:
            self.register_buffer("eps", torch.tensor(float(eps)))

    def forward(self, x, edge_index):
        src, dst = edge_index
        # Sum of neighbour features for every node. Self-loops are *not*
        # expected in edge_index; the centre node is added separately.
        neigh = torch.zeros_like(x)
        neigh.index_add_(0, dst, x[src])
        return self.mlp((1.0 + self.eps) * x + neigh)


def global_sum_pool(x, batch):
    """Sum node features per graph. ``batch[i]`` is node i's graph id."""
    num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
    out = torch.zeros(num_graphs, x.size(1), device=x.device, dtype=x.dtype)
    out.index_add_(0, batch, x)
    return out


class GIN(nn.Module):
    """Multi-layer GIN for graph classification.

    Each layer is followed by batch normalisation and ReLU. Following the
    paper, the graph embedding concatenates the sum-readouts of *every*
    layer (including the input features), so information from all
    neighbourhood radii reaches the classifier; a final linear layer maps
    it to class logits.
    """

    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=3,
                 dropout=0.5, train_eps=True):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        dims = [in_dim] + [hidden_dim] * num_layers
        for i in range(num_layers):
            self.convs.append(GINConv(dims[i], hidden_dim,
                                      train_eps=train_eps))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
        # Readouts of the input and of every layer are concatenated.
        self.lin = nn.Linear(in_dim + num_layers * hidden_dim, out_dim)

    def forward(self, x, edge_index, batch=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        readouts = [global_sum_pool(x, batch)]
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = nn.functional.relu(x)
            x = nn.functional.dropout(x, p=self.dropout,
                                      training=self.training)
            readouts.append(global_sum_pool(x, batch))
        return self.lin(torch.cat(readouts, dim=1))
