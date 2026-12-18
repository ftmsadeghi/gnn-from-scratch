# 04 — GAT

Graph Attention Networks (Veličković et al., 2018) learn *how much each
neighbour matters* instead of weighting neighbours by a fixed function of
the degrees, as GCN does. For an edge `u -> v` a small attention mechanism
scores the pair of transformed features, the scores are normalised over
`v`'s neighbourhood with a softmax, and the output is the
attention-weighted sum:

    e_vu  = LeakyReLU(a^T [W h_v || W h_u])
    alpha = softmax over u in N(v) of e_vu
    h_v'  = sum_u alpha_vu * W h_u

Several attention heads run in parallel: concatenated in hidden layers,
averaged in the final layer, as in the paper. Self-loops are added by
default so a node also attends to itself. The per-node softmax and the
weighted sum are done with `index_reduce_` / `index_add_` over the edge
list — no dense adjacency. Pass `return_attention_weights=True` to inspect
the learned `alpha` per edge and head.

## Run

```bash
python 04_gat/test_gat.py
```
