"""Graph pooling: shrinking a graph while keeping what matters.

Node-level layers (sections 01-10) keep one representation per node.
For graph-level tasks -- classifying a whole molecule, say -- those
representations must eventually become one vector per graph, and
along the way it often helps to *coarsen* the graph hierarchically,
the way pooling shrinks an image in a CNN. This section implements
the two classic answers, plus the plain global readouts they build
on.

*Global pooling* (``global_mean_pool`` and friends) is the readout:
aggregate all node rows of each graph into one row, by mean, sum or
max. It throws the structure away in one step.

*TopK pooling* (Gao & Ji, 2019, *Graph U-Nets*; the same mechanism
as ``TopKPool`` in Cangea et al., 2018) instead *drops* nodes. A
learnable projection vector ``p`` scores every node,

    y = x p / ||p||,

the ``k = ceil(ratio * n)`` highest-scoring nodes survive, their
features are gated by ``sigmoid(y)``, and the pooled graph is the
induced subgraph on the survivors -- edges to dropped nodes simply
disappear. It is cheap and interpretable (you can look at which
nodes were kept), but the hard selection is not differentiable
through the choice itself, only through the gate.

*DiffPool* (Ying et al., 2018, *Hierarchical Graph Representation
Learning with Differentiable Pooling*) makes the assignment soft.
Two GCNs run on the same graph: one produces node embeddings ``Z``,
the other a cluster-assignment matrix ``S = softmax(GCN(x))`` whose
rows are distributions over ``c`` clusters. The coarsened graph is
then pure matrix algebra,

    X' = S^T Z,        A' = S^T A S,

so cluster features are assignment-weighted sums of node features
and two clusters are strongly connected when many edges run between
their members. Everything is differentiable, at the price of a
dense ``A'`` -- fine for the small graphs here, the reason DiffPool
is rarely used on large ones. Two auxiliary losses keep the
assignment honest: a link-prediction term asking ``S S^T`` to
reconstruct the adjacency (nodes that are connected should share a
cluster), and an entropy term pushing each row of ``S`` towards a
single cluster instead of a blurry mix.

As in the earlier sections there is no PyTorch Geometric: global
pooling is ``index_add_`` over a batch vector, TopK is a sort plus
edge re-indexing, and DiffPool's GCNs reuse the ``index_add_``
propagation from section 02.
"""
import math

import torch
import torch.nn as nn


def _check_batch(x, batch):
    if batch is None:
        return torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    if batch.shape != (x.size(0),):
        raise ValueError("batch must have one graph id per node")
    return batch


def global_mean_pool(x, batch=None):
    """Mean of the node rows of each graph: (n, d) -> (num_graphs, d).

    ``batch[i]`` is the graph node ``i`` belongs to; with no batch
    the whole input is one graph. Graph ids are expected to be
    ``0 .. num_graphs - 1``.
    """
    batch = _check_batch(x, batch)
    num_graphs = int(batch.max().item()) + 1 if x.size(0) else 0
    out = torch.zeros(num_graphs, x.size(1), device=x.device,
                      dtype=x.dtype)
    out.index_add_(0, batch, x)
    counts = torch.zeros(num_graphs, device=x.device, dtype=x.dtype)
    counts.index_add_(0, batch,
                       torch.ones(x.size(0), device=x.device,
                                  dtype=x.dtype))
    return out / counts.clamp(min=1).unsqueeze(1)


def global_add_pool(x, batch=None):
    """Sum of the node rows of each graph (sensitive to graph size)."""
    batch = _check_batch(x, batch)
    num_graphs = int(batch.max().item()) + 1 if x.size(0) else 0
    out = torch.zeros(num_graphs, x.size(1), device=x.device,
                      dtype=x.dtype)
    out.index_add_(0, batch, x)
    return out


def global_max_pool(x, batch=None):
    """Element-wise max of the node rows of each graph."""
    batch = _check_batch(x, batch)
    num_graphs = int(batch.max().item()) + 1 if x.size(0) else 0
    out = torch.full((num_graphs, x.size(1)), float("-inf"),
                     device=x.device, dtype=x.dtype)
    out.index_reduce_(0, batch, x, "amax", include_self=True)
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


class TopKPooling(nn.Module):
    """Keep the ``ceil(ratio * n)`` highest-scoring nodes (Gao & Ji).

    Scores are ``y = x p / ||p||`` for a learnable vector ``p``;
    kept features are gated by ``sigmoid(y)`` so gradients still
    reach ``p`` even though the selection itself is discrete. The
    pooled edge list is the induced subgraph on the kept nodes,
    re-indexed to ``0 .. k - 1`` in score order (best node first).
    """

    def __init__(self, in_dim, ratio=0.5):
        super().__init__()
        if in_dim < 1:
            raise ValueError("in_dim must be positive")
        if not 0.0 < ratio <= 1.0:
            raise ValueError("ratio must be in (0, 1]")
        self.ratio = ratio
        self.proj = nn.Parameter(torch.empty(in_dim))
        nn.init.xavier_uniform_(self.proj.unsqueeze(0))

    def forward(self, x, edge_index):
        """Return (x_pooled, edge_index_pooled, perm, scores).

        ``perm`` holds the kept node ids in descending score order,
        so ``x[perm]`` lines up with ``x_pooled`` up to the gate.
        """
        n = x.size(0)
        if n == 0:
            raise ValueError("cannot pool an empty graph")
        scores = x @ (self.proj / self.proj.norm().clamp(min=1e-12))
        k = max(1, math.ceil(self.ratio * n))
        top_scores, perm = torch.topk(scores, k)
        x_pooled = x[perm] * torch.sigmoid(top_scores).unsqueeze(1)

        # Induced subgraph: keep edges with both ends kept, then map
        # old node ids to their position in perm.
        position = torch.full((n,), -1, dtype=torch.long,
                              device=x.device)
        position[perm] = torch.arange(k, device=x.device)
        src, dst = edge_index
        keep = (position[src] >= 0) & (position[dst] >= 0)
        edge_pooled = torch.stack([position[src[keep]],
                                   position[dst[keep]]])
        return x_pooled, edge_pooled, perm, top_scores


def _gcn_propagate(x, edge_index):
    """One symmetrically normalised propagation S x (section 02)."""
    n = x.size(0)
    loops = torch.arange(n, device=x.device)
    edge_index = torch.cat(
        [edge_index, torch.stack([loops, loops])], dim=1)
    deg = torch.zeros(n, device=x.device, dtype=x.dtype)
    deg.index_add_(0, edge_index[1],
                   torch.ones(edge_index.size(1), device=x.device,
                              dtype=x.dtype))
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg == 0] = 0.0
    src, dst = edge_index
    weights = deg_inv_sqrt[src] * deg_inv_sqrt[dst]
    out = torch.zeros_like(x)
    out.index_add_(0, dst, x[src] * weights.unsqueeze(1))
    return out


class _GCN(nn.Module):
    """Two propagation layers with a ReLU between them."""

    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index):
        h = torch.relu(_gcn_propagate(self.lin1(x), edge_index))
        return _gcn_propagate(self.lin2(h), edge_index)


def dense_adjacency(edge_index, num_nodes):
    """Dense (n, n) adjacency with A[dst, src] = 1 for each edge."""
    adj = torch.zeros(num_nodes, num_nodes, device=edge_index.device)
    src, dst = edge_index
    adj[dst, src] = 1.0
    return adj


def coarsen(x, adj, assignment):
    """DiffPool coarsening X' = S^T X and A' = S^T A S.

    ``assignment`` is (n, c) with rows summing to 1, ``x`` is
    (n, d) and ``adj`` is (n, n); returns ((c, d), (c, c)).
    """
    return assignment.t() @ x, assignment.t() @ adj @ assignment


def diffpool_loss(adj, assignment):
    """Link-prediction + entropy auxiliary loss for an assignment.

    ``||A - S S^T||_F / n^2`` asks connected nodes to share a
    cluster; the mean row entropy of ``S`` asks each node to commit
    to one cluster. Both are minimised by a crisp assignment that
    respects the graph's communities.
    """
    n = adj.size(0)
    link = (adj - assignment @ assignment.t()).norm() / (n * n)
    entropy = -(assignment * assignment.clamp(min=1e-12).log()
                ).sum(dim=1).mean()
    return link + entropy


class DiffPool(nn.Module):
    """Differentiable pooling into ``num_clusters`` supernodes.

    An embedding GCN produces node features ``Z`` and an assignment
    GCN produces ``S = softmax(...)`` over clusters; the coarsened
    graph is ``X' = S^T Z``, ``A' = S^T A S``. ``forward`` returns
    ``(x_coarse, adj_coarse, assignment, aux_loss)`` where the
    auxiliary loss is :func:`diffpool_loss` on the input graph --
    add a weighted copy of it to the task loss during training.
    """

    def __init__(self, in_dim, hidden_dim, num_clusters):
        super().__init__()
        if num_clusters < 1:
            raise ValueError("num_clusters must be positive")
        self.num_clusters = num_clusters
        self.embed = _GCN(in_dim, hidden_dim, hidden_dim)
        self.assign = _GCN(in_dim, hidden_dim, num_clusters)

    def forward(self, x, edge_index):
        adj = dense_adjacency(edge_index, x.size(0)).to(x.dtype)
        z = torch.relu(self.embed(x, edge_index))
        assignment = torch.softmax(self.assign(x, edge_index), dim=1)
        x_coarse, adj_coarse = coarsen(z, adj, assignment)
        return x_coarse, adj_coarse, assignment, diffpool_loss(
            adj, assignment)
