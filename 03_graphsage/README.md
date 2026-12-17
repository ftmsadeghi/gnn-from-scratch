# 03 — GraphSAGE

GraphSAGE (Hamilton, Ying & Leskovec, 2017) learns *how to aggregate* a
neighbourhood instead of learning an embedding per node, so the same weights
work on unseen nodes and graphs (inductive learning). A node's own features
are kept separate from its neighbours' and concatenated before the linear
map:

    h_v' = W · concat(h_v, AGG({h_u : u in N(v)}))

Two aggregators from the paper are implemented: `mean` (element-wise mean of
neighbour features) and `pool` (an MLP per neighbour, then element-wise max).
Outputs are L2-normalised, as in the paper. `sample_neighbors` caps the
fan-out per node — the neighbour sampling that keeps GraphSAGE scalable on
large graphs.

## Run

```bash
python 03_graphsage/test_graphsage.py
```
