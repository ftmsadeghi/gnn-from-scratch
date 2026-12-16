# 02 — GCN

The Graph Convolutional Network (Kipf & Welling, 2017) is the simplest
useful GNN layer: add self-loops, symmetrically normalise by node degree,
then aggregate neighbours with a shared linear map.

    H' = D̂^{-1/2} Â D̂^{-1/2} H W,   Â = A + I

The normalisation keeps high-degree nodes from dominating and makes the
propagation stable when layers are stacked.

## Run

```bash
python 02_gcn/test_gcn.py
```
