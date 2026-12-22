"""APPNP (Klicpera et al., 2019), from scratch.

*Predict then Propagate* decouples the two jobs a GCN (section 02)
interleaves. First an ordinary MLP predicts from each node's own
features, ignoring the graph entirely:

    H = f_theta(X)

Then those predictions -- not the features -- are propagated with
personalised PageRank (PPNP):

    Z = softmax(alpha (I - (1 - alpha) S)^{-1} H),
    S = D_hat^{-1/2} A_hat D_hat^{-1/2},   A_hat = A + I

The teleport probability ``alpha`` is the chance that a random walk
restarts at its root node instead of following an edge, so influence
decays with distance and each node keeps a fixed share of its own
prediction. That is what lets propagation run for many hops without
the over-smoothing of section 10: ``alpha`` sets the reach of the
neighbourhood, independently of the depth of the MLP.

The exact PPNP matrix is dense, so APPNP approximates it with ``k``
steps of power iteration, each one a sparse propagation plus a
teleport back to ``H``:

    Z^(0) = H,   Z^(t+1) = (1 - alpha) S Z^(t) + alpha H

As ``k`` grows this converges to the exact PPNP solution. The paper
uses ``alpha = 0.1`` and ``k = 10``. Propagation has no parameters;
gradients flow through it into the MLP, so the model trains end to end.

As in sections 02 and 07, no dense adjacency is built for APPNP:
normalisation weights are computed per edge and each step is one
``index_add_`` over the edge list. (``ppnp_exact`` below does build
the dense matrix -- it exists only to check the approximation on
small graphs.)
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


def _check(alpha, k):
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if k < 0:
        raise ValueError("k must be non-negative")


def propagate(h, edge_index, alpha=0.1, k=10):
    """Approximate personalised PageRank propagation of ``h`` (APPNP).

    Runs ``k`` power-iteration steps
    ``z <- (1 - alpha) S z + alpha h`` starting from ``z = h``.
    ``k = 0`` or ``alpha = 1`` returns ``h`` unchanged: no neighbour
    information is mixed in at all.
    """
    _check(alpha, k)
    edge_index, w = gcn_norm(edge_index, h.size(0))
    src, dst = edge_index
    z = h
    for _ in range(k):
        nxt = torch.zeros_like(z)
        nxt.index_add_(0, dst, z[src] * w.unsqueeze(1))
        z = (1.0 - alpha) * nxt + alpha * h
    return z


def ppnp_exact(h, edge_index, alpha=0.1):
    """Exact PPNP propagation, alpha (I - (1 - alpha) S)^{-1} h.

    Builds the dense propagation matrix, so this is only practical
    for small graphs; it is here to verify that ``propagate``
    converges to it as ``k`` grows.
    """
    _check(alpha, 0)
    num_nodes = h.size(0)
    edge_index, w = gcn_norm(edge_index, num_nodes)
    s = torch.zeros(num_nodes, num_nodes, device=h.device, dtype=h.dtype)
    s.index_put_((edge_index[1], edge_index[0]),
                 w.to(h.dtype), accumulate=True)
    eye = torch.eye(num_nodes, device=h.device, dtype=h.dtype)
    return alpha * torch.linalg.solve(eye - (1.0 - alpha) * s, h)


class APPNP(nn.Module):
    """APPNP for node classification: MLP prediction, then propagation.

    The MLP never sees the graph and the propagation has no
    parameters, so the two can be tuned independently: ``hidden_dim``
    for prediction capacity, ``alpha`` and ``k`` for how far
    predictions travel. ``forward`` returns logits (apply softmax /
    log-softmax in the loss, as in the earlier sections).
    """

    def __init__(self, in_dim, hidden_dim, out_dim,
                 alpha=0.1, k=10, dropout=0.5):
        super().__init__()
        _check(alpha, k)
        self.alpha = alpha
        self.k = k
        self.dropout = dropout
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)

    def predict(self, x):
        """The graph-free MLP prediction H = f_theta(X)."""
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        x = torch.relu(self.lin1(x))
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        return self.lin2(x)

    def forward(self, x, edge_index):
        h = self.predict(x)
        return propagate(h, edge_index, alpha=self.alpha, k=self.k)
