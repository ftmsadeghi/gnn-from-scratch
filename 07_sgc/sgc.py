"""Simplifying Graph Convolutional Networks (Wu et al., 2019), from scratch.

A K-layer GCN (section 02) interleaves propagation and non-linearity:

    H^(l+1) = sigma(S H^(l) W^(l)),   S = D_hat^{-1/2} A_hat D_hat^{-1/2}

Wu et al. asked how much of that machinery is actually needed and found
that, on citation benchmarks, most of it is not: removing the
non-linearities between layers and collapsing the weight matrices into a
single Theta barely hurts accuracy, while making training far cheaper.
The result is SGC:

    Z = softmax(S^K X Theta)

Propagation (``S^K X``) no longer depends on any parameter, so it can be
precomputed once for the whole graph; training then reduces to logistic
regression on the smoothed features. K is the only structural choice:
it sets how many hops each node's features are averaged over. Larger K
smooths more (and eventually over-smooths -- section 10), K = 0 ignores
the graph entirely and is plain logistic regression on X.

As in section 02, no dense adjacency is built: symmetric-normalisation
weights are computed per edge and each propagation step is one
``index_add_`` over the edge list.
"""
import torch
import torch.nn as nn


def gcn_norm(edge_index, num_nodes):
    """Return edge_index with self-loops and symmetric-normalisation weights.

    Same normalisation as section 02: S = D_hat^{-1/2} A_hat D_hat^{-1/2}
    with A_hat = A + I.
    """
    device = edge_index.device
    loops = torch.arange(num_nodes, device=device)
    loops = torch.stack([loops, loops])
    edge_index = torch.cat([edge_index, loops], dim=1)
    deg = torch.zeros(num_nodes, device=device)
    deg.index_add_(0, edge_index[1],
                   torch.ones(edge_index.size(1), device=device))
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg == 0] = 0.0
    src, dst = edge_index
    weights = deg_inv_sqrt[src] * deg_inv_sqrt[dst]
    return edge_index, weights


def propagate(x, edge_index, k=2):
    """Return S^k x: ``k`` rounds of normalised neighbour averaging.

    This is the parameter-free part of SGC and can be precomputed once,
    before training starts. ``k=0`` returns ``x`` unchanged.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    edge_index, w = gcn_norm(edge_index, x.size(0))
    src, dst = edge_index
    out = x
    for _ in range(k):
        nxt = torch.zeros_like(out)
        nxt.index_add_(0, dst, out[src] * w.unsqueeze(1))
        out = nxt
    return out


class SGC(nn.Module):
    """SGC for node classification: precomputed propagation + one linear map.

    ``forward`` propagates on the fly, which is convenient for small
    graphs; for training on a fixed graph, call ``propagate`` once and
    feed the result to ``forward_propagated`` (or just to ``self.lin``)
    so the K smoothing steps are not repeated every epoch.
    """

    def __init__(self, in_dim, out_dim, k=2, bias=True):
        super().__init__()
        if k < 0:
            raise ValueError("k must be non-negative")
        self.k = k
        self.lin = nn.Linear(in_dim, out_dim, bias=bias)

    def forward_propagated(self, x_propagated):
        """Classify features that have already been through ``propagate``."""
        return self.lin(x_propagated)

    def forward(self, x, edge_index):
        return self.lin(propagate(x, edge_index, self.k))
