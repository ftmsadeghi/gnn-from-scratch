# 06 — GATv2

GATv2 (Brody et al., 2022, *How Attentive are Graph Attention
Networks?*) fixes a subtle flaw in GAT (section 04): its attention is
**static**. In GAT's score

    e_vu = LeakyReLU(a^T [W h_v || W h_u])
         = LeakyReLU(a_dst . W h_v + a_src . W h_u)

the target's term `a_dst . W h_v` is identical for every neighbour, and
LeakyReLU is monotone, so neighbours are always ranked by
`a_src . W h_u` alone. Every node agrees on which neighbour matters
most, no matter who is asking — the attention cannot really depend on
the query.

GATv2 moves the non-linearity before the attention vector:

    e_vu   = a^T LeakyReLU(W [h_v || h_u])
           = a^T LeakyReLU(W_dst h_v + W_src h_u)
    alpha  = softmax over u in N(v) of e_vu
    h_v'   = sum_u alpha_vu * W_src h_u

Now the score is a genuine function of the pair (**dynamic**
attention, as in Transformers): the neighbour ranking can flip from
one query node to another. The test file builds a four-node example
where exactly that happens — two queries attend to the same two
sources and rank them in opposite orders, which no GAT layer can
express.

Everything else follows section 04: several heads in parallel
(concatenated in hidden layers, averaged in the final layer),
self-loops by default, and the per-node softmax and weighted sum done
with `index_reduce_` / `index_add_` over the edge list, no dense
adjacency. `share_weights=True` ties `W_dst` and `W_src` into one map,
as in GAT; pass `return_attention_weights=True` to inspect the learned
`alpha` per edge and head.

## Run

```bash
python 06_gatv2/test_gatv2.py
```
