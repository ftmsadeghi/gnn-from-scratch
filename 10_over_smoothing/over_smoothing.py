"""Over-smoothing: why deep GNNs collapse, and two simple fixes.

Every propagation step replaces a node's representation by a weighted
average of its neighbours' (sections 01-09). Averaging is a smoothing
operation, so repeating it many times makes all node representations
in a connected component converge to (a degree-scaled copy of) one
common vector -- the nodes become indistinguishable and a classifier
on top has nothing left to work with. This is *over-smoothing*
(Li, Han & Wu, 2018, *Deeper Insights into Graph Convolutional
Networks for Semi-Supervised Learning*), and it is why plain GCNs
(section 02) are usually only two layers deep, even though a deeper
network would have a wider receptive field.

The standard way to measure it is the (normalised) Dirichlet energy
of the representations H,

    E(H) = 1/2 sum_{(u, v) in E} || h_u / sqrt(d_hat_u)
                                     - h_v / sqrt(d_hat_v) ||^2
         = trace(H^T (I - S) H),
    S = D_hat^{-1/2} A_hat D_hat^{-1/2},   A_hat = A + I,

which is large when neighbours look different and zero exactly when
every h_u is the same vector scaled by sqrt(d_hat_u). One propagation
step H <- S H can only decrease E: in the eigenbasis of S each
component with eigenvalue lambda < 1 is multiplied by lambda, so its
contribution to E shrinks by lambda^2, and repeated steps drive
E to 0 exponentially fast. ``propagation_history`` below lets you
watch that happen, and ``mean_cosine_similarity`` shows the same
collapse from the other side: pairwise cosines tend to 1.

Two classic mitigations are implemented here:

* *Initial residual* (the idea behind APPNP, section 08, and GCNII):
  mix a fixed share of the *input* representations back in at every
  step,  H <- (1 - alpha) S H + alpha H^(0).  Propagation can then
  run for many steps while each node keeps its own identity, and the
  energy settles at a positive value instead of collapsing to 0.
* *PairNorm* (Zhao & Akoglu, 2020, *PairNorm: Tackling
  Oversmoothing in GNNs*): after each layer, centre the
  representations and rescale them so the total pairwise distance
  between nodes stays constant. If the representations start to
  collapse, the rescaling stretches the remaining differences back
  out.

``DeepGCN`` stacks many propagation layers with either fix switched
on or off, so the difference is visible in one model. As in the
earlier sections, propagation is one ``index_add_`` over the edge
list and no dense adjacency is built.
"""
import torch
import torch.nn as nn


def gcn_norm(edge_index, num_nodes):
    """Return edge_index with self-loops and symmetric-normalisation weights.

    Same normalisation as section 02: S = D_hat^{-1/2} A_hat D_hat^{-1/2}
    with A_hat = A + I. The returned degrees are d_hat, the degrees
    *with* self-loops, which the Dirichlet energy also needs.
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
    return edge_index, weights, deg


def _check(steps, alpha):
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")


def propagate_once(x, edge_index, weights):
    """One smoothing step S x, given weights from ``gcn_norm``."""
    src, dst = edge_index
    out = torch.zeros_like(x)
    out.index_add_(0, dst, x[src] * weights.unsqueeze(1))
    return out


def propagation_history(x, edge_index, steps, alpha=0.0):
    """Return [H^(0), H^(1), ..., H^(steps)] under repeated propagation.

    Each step is H <- (1 - alpha) S H + alpha H^(0). With the default
    ``alpha = 0`` this is plain repeated averaging, S^k X, and the
    representations collapse; ``alpha > 0`` is the initial-residual
    fix, and ``alpha = 1`` never leaves the input at all.
    """
    _check(steps, alpha)
    edge_index, w, _ = gcn_norm(edge_index, x.size(0))
    history = [x]
    h = x
    for _ in range(steps):
        h = (1.0 - alpha) * propagate_once(h, edge_index, w) + alpha * x
        history.append(h)
    return history


def dirichlet_energy(x, edge_index):
    """Normalised Dirichlet energy E(x) = trace(x^T (I - S) x).

    Computed edge by edge as
    ``1/2 sum_{(u, v)} || x_u/sqrt(d_hat_u) - x_v/sqrt(d_hat_v) ||^2``
    over the edges *without* self-loops (a self-loop contributes 0
    anyway). ``edge_index`` is expected to list each undirected edge
    in both directions, as in the earlier sections; the factor 1/2
    then makes the sum run over undirected edges once. E is 0
    exactly when all rows of x agree up to the sqrt(d_hat) scaling,
    and isolated nodes contribute nothing.
    """
    _, _, deg = gcn_norm(edge_index, x.size(0))
    scaled = x / deg.sqrt().unsqueeze(1)
    src, dst = edge_index
    diff = scaled[src] - scaled[dst]
    return 0.5 * (diff * diff).sum()


def mean_cosine_similarity(x):
    """Mean cosine similarity over all unordered pairs of rows of x.

    Tends to 1 as representations over-smooth. Pairs involving a zero
    row are skipped (their cosine is undefined); if there are no
    usable pairs the result is 0.
    """
    norms = x.norm(dim=1)
    usable = norms > 0
    if usable.sum() < 2:
        return torch.zeros((), device=x.device, dtype=x.dtype)
    unit = x[usable] / norms[usable].unsqueeze(1)
    sims = unit @ unit.t()
    n = unit.size(0)
    mask = ~torch.eye(n, dtype=torch.bool, device=x.device)
    return sims[mask].mean()


class PairNorm(nn.Module):
    """PairNorm (Zhao & Akoglu, 2020): keep pairwise distances fixed.

    Centres the rows of x and rescales them so the mean squared row
    norm equals ``scale**2``. Since
    ``sum_{i, j} ||x_i - x_j||^2 = 2 n sum_i ||x_i - mean||^2`` for
    centred rows, this pins the total pairwise squared distance to
    ``2 n^2 scale**2`` whatever the previous layer did -- collapsing
    representations get stretched back apart instead of shrinking
    to a point. A constant input has nothing to stretch and maps
    to zeros.
    """

    def __init__(self, scale=1.0, eps=1e-6):
        super().__init__()
        if scale <= 0:
            raise ValueError("scale must be positive")
        self.scale = scale
        self.eps = eps

    def forward(self, x):
        centred = x - x.mean(dim=0, keepdim=True)
        mean_sq_norm = (centred * centred).sum(dim=1).mean()
        return self.scale * centred / (mean_sq_norm + self.eps).sqrt()


class DeepGCN(nn.Module):
    """A deliberately deep GCN, with the over-smoothing fixes as switches.

    An input projection produces H^(0); then ``num_layers`` rounds of
    ``H <- S (H W)`` (with ReLU) are applied, and an output projection
    gives logits. With ``alpha = 0`` and ``pair_norm = False`` this
    is a plain deep GCN and its hidden representations collapse as
    ``num_layers`` grows. ``alpha > 0`` adds the initial residual
    ``H <- (1 - alpha) H + alpha H^(0)`` after every layer (as in
    GCNII), and ``pair_norm = True`` applies PairNorm after every
    layer instead; the two can also be combined.
    """

    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=8,
                 alpha=0.0, pair_norm=False, dropout=0.5):
        super().__init__()
        _check(num_layers, alpha)
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        self.num_layers = num_layers
        self.alpha = alpha
        self.dropout = dropout
        self.input_lin = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers))
        self.output_lin = nn.Linear(hidden_dim, out_dim)
        self.pair_norm = PairNorm() if pair_norm else None

    def hidden(self, x, edge_index):
        """Hidden representations after all propagation layers."""
        edge_index, w, _ = gcn_norm(edge_index, x.size(0))
        h0 = torch.relu(self.input_lin(x))
        h = h0
        for lin in self.layers:
            h = propagate_once(lin(h), edge_index, w)
            h = torch.relu(h)
            if self.alpha > 0:
                h = (1.0 - self.alpha) * h + self.alpha * h0
            if self.pair_norm is not None:
                h = self.pair_norm(h)
            h = nn.functional.dropout(h, p=self.dropout,
                                      training=self.training)
        return h

    def forward(self, x, edge_index):
        return self.output_lin(self.hidden(x, edge_index))
