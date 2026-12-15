# 01 — Message Passing Basics

Every GNN layer is message passing: nodes send messages along edges,
each node aggregates the messages it receives, then updates its own
representation.

- `aggregate(x, edge_index, aggr)` — sum / mean / max aggregation with
  `index_add_`, no graph library needed.
- `add_self_loops` — let a node also listen to itself.
- `MessagePassingLayer` — `h' = ReLU(W_self h + W_neigh · AGG(neighbours))`,
  the template that GCN, GraphSAGE and GAT all specialise.

Run the checks:

```bash
python test_message_passing.py
```
