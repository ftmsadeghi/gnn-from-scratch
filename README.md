# GNN from Scratch

Implementing classic graph neural network models from scratch in PyTorch —
no PyTorch Geometric, just tensors, `index_add_`, and the ideas themselves.
One section is added every day.

## Roadmap

- [x] 01 — Message passing basics
- [x] 02 — GCN
- [x] 03 — GraphSAGE
- [x] 04 — GAT
- [ ] 05 — GIN
- [ ] 06 — GATv2
- [ ] 07 — SGC
- [ ] 08 — APPNP
- [ ] 09 — ChebNet
- [ ] 10 — Over-smoothing
- [ ] 11 — Graph pooling (TopK, DiffPool)
- [ ] 12 — Positional encodings (Laplacian PE, RWSE)
- [ ] 13 — Graph Transformer
- [ ] 14 — Applications: node classification, link prediction, graph classification

Each section lives in its own folder with the implementation, a short
explanation, and a runnable test.

## Setup

```bash
pip install -r requirements.txt
python 01_message_passing/test_message_passing.py
```
