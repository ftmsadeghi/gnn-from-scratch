"""Positional encodings: giving nodes a sense of where they sit.

Message passing (sections 01-11) is permutation-equivariant: two
nodes with the same features and the same neighbourhood structure
receive identical representations, however far apart in the graph
they are. Transformers on sequences fix the analogous problem with
positional encodings, and graph models borrow the idea: compute a
fixed, structure-derived vector per node and add it (through a
learned projection) to the node features before the main layers.

This section implements the two standard choices.

*Laplacian positional encoding* (Dwivedi et al., 2020, *Benchmarking
Graph Neural Networks*) takes the eigenvectors of the graph
Laplacian belonging to its smallest non-trivial eigenvalues -- the
graph analogue of the low-frequency Fourier basis on a line. The
first eigenvector (constant, eigenvalue 0) carries no positional
information and is dropped; the next ones vary smoothly over the
graph, so nearby nodes get similar encodings and distant nodes get
different ones. Two caveats are intrinsic, not implementation
details: an eigenvector is only defined up to sign (``v`` and
``-v`` are equally valid), and eigenvectors sharing an eigenvalue
are only defined up to rotation within their subspace. Here each
column's sign is canonicalised (its largest-magnitude entry is made
positive) for reproducibility, and :func:`random_sign_flip` provides
the usual training-time augmentation -- flip each column's sign at
random so the model cannot overfit to an arbitrary sign choice.

*Random-walk structural encoding* (RWSE; Dwivedi et al., 2022,
*Graph Neural Networks with Learnable Structural and Positional
Representations*) instead records, for each node ``i`` and each walk
length ``t = 1..K``, the probability that a random walk starting at
``i`` is back at ``i`` after ``t`` steps: the diagonal of ``P^t``
for the random-walk transition matrix ``P = D^-1 A``. It describes
the local structure around a node (how clustered / bipartite /
tree-like it is) rather than its global position, has no sign
ambiguity, and is cheap: ``K`` dense matrix multiplications, or
sparse propagation on larger graphs.

Both encodings here are dense and meant for the small graphs of
this repository. Edges are treated as undirected: the adjacency is
symmetrised and self-loops are removed, so each undirected edge may
be listed once or in both directions.
"""
import torch
import torch.nn as nn


def _dense_adjacency(edge_index, num_nodes):
    """Symmetric (n, n) 0/1 adjacency with self-loops removed."""
    if num_nodes < 1:
        raise ValueError("num_nodes must be positive")
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape (2, num_edges)")
    adj = torch.zeros(num_nodes, num_nodes, device=edge_index.device)
    if edge_index.size(1):
        src, dst = edge_index
        if int(src.min()) < 0 or int(dst.min()) < 0 or \
                int(src.max()) >= num_nodes or \
                int(dst.max()) >= num_nodes:
            raise ValueError("edge_index contains a node id out of range")
        adj[dst, src] = 1.0
        adj = torch.maximum(adj, adj.t())
        adj.fill_diagonal_(0.0)
    return adj


def normalized_laplacian(edge_index, num_nodes):
    """Symmetrically normalised Laplacian ``I - D^-1/2 A D^-1/2``.

    Isolated nodes get a zero row/column (the ``D^-1/2`` factor is
    defined as 0 there) instead of the identity row the bare formula
    would give, matching the convention of section 02.
    """
    adj = _dense_adjacency(edge_index, num_nodes)
    deg = adj.sum(dim=1)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg == 0] = 0.0
    scaled = adj * deg_inv_sqrt.unsqueeze(0) * deg_inv_sqrt.unsqueeze(1)
    lap = torch.eye(num_nodes, device=adj.device) - scaled
    lap[deg == 0] = 0.0
    lap[:, deg == 0] = 0.0
    return lap


def _canonicalise_signs(pe):
    """Flip each column so its largest-magnitude entry is positive."""
    if pe.size(1) == 0:
        return pe
    idx = pe.abs().argmax(dim=0)
    signs = torch.sign(pe[idx, torch.arange(pe.size(1), device=pe.device)])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return pe * signs.unsqueeze(0)


def laplacian_positional_encoding(edge_index, num_nodes, k,
                                  normalized=True):
    """First ``k`` non-trivial Laplacian eigenvectors, shape (n, k).

    Eigenvectors are ordered by increasing eigenvalue and the
    trivial first one (constant on each connected component,
    eigenvalue 0) is dropped. If the graph has fewer than ``k + 1``
    nodes the missing columns are zero-padded, so the output width
    is always exactly ``k``. Column signs are canonicalised (see
    the module docstring); use :func:`random_sign_flip` during
    training if the model should be sign-invariant.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    if k == 0:
        return torch.zeros(num_nodes, 0, device=edge_index.device)
    if normalized:
        lap = normalized_laplacian(edge_index, num_nodes)
    else:
        adj = _dense_adjacency(edge_index, num_nodes)
        lap = torch.diag(adj.sum(dim=1)) - adj
    # eigh returns eigenvalues in increasing order for symmetric input.
    _, eigvecs = torch.linalg.eigh(lap)
    pe = eigvecs[:, 1:k + 1]
    if pe.size(1) < k:
        pad = torch.zeros(num_nodes, k - pe.size(1),
                          device=pe.device, dtype=pe.dtype)
        pe = torch.cat([pe, pad], dim=1)
    return _canonicalise_signs(pe)


def random_sign_flip(pe, generator=None):
    """Flip each column of ``pe`` independently with probability 1/2.

    Training-time augmentation for Laplacian PE: ``v`` and ``-v``
    describe the same position, so the model should not depend on
    which sign the eigensolver happened to return.
    """
    signs = torch.randint(0, 2, (1, pe.size(1)), device=pe.device,
                          generator=generator) * 2 - 1
    return pe * signs.to(pe.dtype)


def random_walk_matrix(edge_index, num_nodes):
    """Row-stochastic transition matrix ``P = D^-1 A``.

    Row ``i`` is the distribution of one random-walk step from node
    ``i``; isolated nodes get an all-zero row (the walk dies there).
    """
    adj = _dense_adjacency(edge_index, num_nodes)
    deg = adj.sum(dim=1, keepdim=True)
    return adj / deg.clamp(min=1.0)


def random_walk_structural_encoding(edge_index, num_nodes, walk_length):
    """RWSE: return probabilities ``diag(P^t)`` for ``t = 1..K``.

    Returns an ``(n, walk_length)`` tensor whose column ``t - 1``
    is the probability that a random walk starting at each node is
    back at that node after exactly ``t`` steps. On a bipartite
    graph all odd columns are zero; a node in many triangles has a
    large ``t = 3`` entry; an isolated node is all zeros.
    """
    if walk_length < 0:
        raise ValueError("walk_length must be non-negative")
    if walk_length == 0:
        return torch.zeros(num_nodes, 0, device=edge_index.device)
    trans = random_walk_matrix(edge_index, num_nodes)
    power = torch.eye(num_nodes, device=trans.device)
    columns = []
    for _ in range(walk_length):
        power = power @ trans
        columns.append(torch.diagonal(power))
    return torch.stack(columns, dim=1)


class PositionalEncoding(nn.Module):
    """Project Laplacian PE + RWSE and add them to node features.

    A small MLP maps the concatenated ``(pe_dim + rwse_steps)``
    encoding of each node to the feature width, and the result is
    added to ``x`` -- the graph analogue of adding sinusoidal
    encodings to token embeddings. Either encoding can be switched
    off by setting its width to 0. The encodings themselves are
    fixed functions of the graph (no gradient flows into them);
    only the projection is learned. With ``sign_flip=True`` the
    Laplacian columns are sign-flipped at random in training mode.
    """

    def __init__(self, feature_dim, pe_dim=8, rwse_steps=8,
                 hidden_dim=None, sign_flip=False):
        super().__init__()
        if feature_dim < 1:
            raise ValueError("feature_dim must be positive")
        if pe_dim < 0 or rwse_steps < 0:
            raise ValueError("pe_dim and rwse_steps must be non-negative")
        if pe_dim + rwse_steps == 0:
            raise ValueError("at least one encoding must be enabled")
        self.pe_dim = pe_dim
        self.rwse_steps = rwse_steps
        self.sign_flip = sign_flip
        hidden_dim = hidden_dim or feature_dim
        self.proj = nn.Sequential(
            nn.Linear(pe_dim + rwse_steps, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, x, edge_index):
        parts = []
        if self.pe_dim:
            pe = laplacian_positional_encoding(
                edge_index, x.size(0), self.pe_dim)
            if self.sign_flip and self.training:
                pe = random_sign_flip(pe)
            parts.append(pe)
        if self.rwse_steps:
            parts.append(random_walk_structural_encoding(
                edge_index, x.size(0), self.rwse_steps))
        encoding = torch.cat(parts, dim=1).to(x.dtype)
        return x + self.proj(encoding)
