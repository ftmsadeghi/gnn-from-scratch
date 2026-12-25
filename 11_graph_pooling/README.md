# 11 — Graph pooling (TopK, DiffPool)

The layers so far keep one representation per node. Graph-level
tasks — classifying a whole molecule, say — need one vector per
graph, and, as with pooling in a CNN, it often helps to shrink the
graph hierarchically on the way there instead of collapsing it in
one step. This section implements the two classic ways to do that,
plus the plain global readouts underneath them.

**Global pooling** is the readout: `global_mean_pool`,
`global_add_pool` and `global_max_pool` aggregate the node rows of
each graph (given by a `batch` vector of graph ids) into one row
per graph. Mean is insensitive to graph size, sum is not, and max
keeps only the strongest signal per feature. Structure is discarded
in a single step.

**TopK pooling** (Gao & Ji, 2019, *Graph U-Nets*) instead *drops*
nodes. A learnable projection vector `p` scores every node,
`y = x p / ||p||`; the `ceil(ratio * n)` highest-scoring nodes
survive with their features gated by `sigmoid(y)`, and the pooled
graph is the induced subgraph on the survivors — edges to dropped
nodes disappear, the rest are re-indexed. It is cheap and
interpretable (you can inspect which nodes were kept), but the hard
selection itself is not differentiable; gradients reach `p` only
through the gate.

**DiffPool** (Ying et al., 2018) makes the assignment soft. Two
GCNs run on the same graph: one produces node embeddings `Z`, the
other a cluster-assignment matrix `S = softmax(GCN(x))` whose rows
are distributions over `c` clusters. Coarsening is then matrix
algebra,

    X' = S^T Z,        A' = S^T A S,

so a cluster's features are the assignment-weighted sum of its
nodes' features, and two clusters are strongly connected when many
edges run between their members. Everything is differentiable, at
the price of a dense coarsened adjacency — fine for small graphs,
the reason DiffPool is rarely used on large ones. Two auxiliary
losses keep the assignment honest: a link-prediction term asking
`S S^T` to reconstruct `A` (connected nodes should share a
cluster) and an entropy term pushing each row of `S` to commit to
one cluster. `DiffPool.forward` returns the coarsened features and
adjacency, the assignment, and that auxiliary loss to add (weighted)
to the task loss.

As in the earlier sections there is no PyTorch Geometric: global
pooling is `index_add_` over the batch vector, TopK is a sort plus
edge re-indexing, and DiffPool's GCNs reuse the `index_add_`
propagation from section 02.

## Run

```bash
python 11_graph_pooling/test_graph_pooling.py
```
