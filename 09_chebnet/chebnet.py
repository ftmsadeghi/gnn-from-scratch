"""ChebNet (Defferrard, Bresson & Vandergheynst, 2016), from scratch.

ChebNet is where the spectral view of graph convolution becomes
practical. A spectral filter is a function of the normalised graph
Laplacian

    L = I - D^{-1/2} A D^{-1/2},

applied as ``g(L) X``. Computing ``g(L)`` naively needs the full
eigendecomposition of ``L`` -- O(N^3), dense, and not localised.
ChebNet instead parametrises the filter as a polynomial of degree
``K - 1`` in ``L``, expanded in Chebyshev polynomials:

    g(L) X  ~=  sum_{k=0}^{K-1} theta_k T_k(L_tilde) X,
    L_tilde  =  2 L / lambda_max - I,

where ``lambda_max`` is the largest eigenvalue of ``L`` (at most 2
for the normalised Laplacian, and the paper often just uses 2).
``L_tilde`` rescales the spectrum into [-1, 1], the interval where
Chebyshev polynomials are well behaved. The terms are built by the
three-term recurrence

    T_0(z) = 1,   T_1(z) = z,   T_k(z) = 2 z T_{k-1}(z) - T_{k-2}(z),

so ``T_k(L_tilde) X`` costs one sparse propagation per ``k`` and no
eigendecomposition or dense matrix is ever needed. Because it is a
polynomial of degree ``K - 1`` in ``L``, the filter is exactly
``K - 1``-hop localised: a node's output can only depend on nodes
within ``K - 1`` hops, yet (unlike stacking ``K - 1`` GCN layers,
section 02) each hop distance gets its own learned weight
``Theta_k`` and there is no non-linearity in between. GCN itself is
the first-order special case: ``K = 2`` with ``lambda_max = 2`` and
the two coefficients tied together.

As in the earlier sections, propagation is one ``index_add_`` over
the edge list. Note there are no self-loops here: they are already
inside ``L`` through the identity term.
"""
import torch
import torch.nn as nn


def _check(k, lambda_max):
    if k < 1:
        raise ValueError("K must be at least 1")
    if lambda_max <= 0:
        raise ValueError("lambda_max must be positive")


def sym_norm_weights(edge_index, num_nodes):
    """Weights of S = D^{-1/2} A D^{-1/2} for each edge (no self-loops).

    Isolated nodes get degree 0 and contribute no edges, so their row
    of S is zero and their row of L = I - S is just the identity.
    """
    device = edge_index.device
    deg = torch.zeros(num_nodes, device=device)
    deg.index_add_(0, edge_index[1],
                   torch.ones(edge_index.size(1), device=device))
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg == 0] = 0.0
    src, dst = edge_index
    return deg_inv_sqrt[src] * deg_inv_sqrt[dst]


def scaled_laplacian_apply(x, edge_index, lambda_max=2.0):
    """Return L_tilde X = (2 / lambda_max) L X - X, sparsely.

    L X = X - S X with S = D^{-1/2} A D^{-1/2}, so this is one
    ``index_add_`` propagation plus two scalings of ``x`` itself.
    """
    _check(1, lambda_max)
    w = sym_norm_weights(edge_index, x.size(0))
    src, dst = edge_index
    sx = torch.zeros_like(x)
    sx.index_add_(0, dst, x[src] * w.unsqueeze(1))
    laplacian_x = x - sx
    return (2.0 / lambda_max) * laplacian_x - x


def chebyshev_terms(x, edge_index, k, lambda_max=2.0):
    """Return [T_0(L_tilde) X, ..., T_{K-1}(L_tilde) X] by recurrence.

    Term ``i`` mixes in nodes up to ``i`` hops away, so the list is
    also a tour of the neighbourhood at increasing radii.
    """
    _check(k, lambda_max)
    terms = [x]
    if k == 1:
        return terms
    terms.append(scaled_laplacian_apply(x, edge_index, lambda_max))
    for _ in range(2, k):
        nxt = (2.0 * scaled_laplacian_apply(terms[-1], edge_index,
                                            lambda_max)
               - terms[-2])
        terms.append(nxt)
    return terms


class ChebConv(nn.Module):
    """One ChebNet layer: sum_k T_k(L_tilde) X Theta_k (+ bias).

    ``Theta_k`` is a separate ``in_dim x out_dim`` weight matrix for
    each polynomial term, so the layer learns how much each hop
    distance should contribute. ``K = 1`` keeps only ``T_0 = I`` and
    the layer degenerates to a plain linear map that ignores the
    graph.
    """

    def __init__(self, in_dim, out_dim, k=3, lambda_max=2.0):
        super().__init__()
        _check(k, lambda_max)
        self.k = k
        self.lambda_max = lambda_max
        self.weight = nn.Parameter(torch.empty(k, in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.weight.view(k * in_dim, out_dim))

    def forward(self, x, edge_index):
        terms = chebyshev_terms(x, edge_index, self.k, self.lambda_max)
        out = self.bias.expand(x.size(0), -1)
        for term, theta in zip(terms, self.weight):
            out = out + term @ theta
        return out


class ChebNet(nn.Module):
    """Two-layer ChebNet for node classification.

    Each layer already sees ``K - 1`` hops, so two layers with the
    default ``K = 3`` have a 4-hop receptive field -- wider than a
    two-layer GCN, with a learned weight per hop distance inside
    each layer.
    """

    def __init__(self, in_dim, hidden_dim, out_dim,
                 k=3, lambda_max=2.0, dropout=0.5):
        super().__init__()
        self.conv1 = ChebConv(in_dim, hidden_dim, k=k,
                              lambda_max=lambda_max)
        self.conv2 = ChebConv(hidden_dim, out_dim, k=k,
                              lambda_max=lambda_max)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)
