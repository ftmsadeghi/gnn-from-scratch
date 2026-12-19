# 05 — GIN

Graph Isomorphism Networks (Xu et al., 2019) ask how expressive a GNN can
be. The Weisfeiler–Lehman (WL) graph isomorphism test is an upper bound for
message-passing GNNs, and GIN is built to match it. Two choices do the
work: **sum aggregation**, which keeps neighbour counts and so distinguishes
multisets that mean/max pooling cannot (e.g. `{a, a}` from `{a}`), and an
**MLP update**, which can approximate the injective function WL needs where
a single linear map cannot.

    h_v' = MLP( (1 + eps) * h_v + sum_{u in N(v)} h_u )

`eps` is a learnable scalar weighting the centre node against its
neighbours. There is no degree normalisation and no self-loop in the edge
list — the centre node enters through the `(1 + eps)` term.

GIN was proposed for graph classification, so the model here pools node
embeddings into a graph embedding with a sum readout (again, to preserve
counts). A `batch` vector assigns each node to a graph, so several
disconnected graphs can be processed as one big graph. Following the paper,
the readouts of the input and of every layer are concatenated before the
final linear classifier, so all neighbourhood radii contribute.

## Run

```bash
python 05_gin/test_gin.py
```
