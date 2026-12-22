# 08 — APPNP

APPNP (Klicpera et al., 2019, *Predict then Propagate*) separates the
two jobs a GCN (section 02) interleaves. First an ordinary MLP
predicts from each node's own features, ignoring the graph:

    H = f_theta(X)

Then those predictions are propagated with personalised PageRank:

    Z = softmax(alpha (I - (1 - alpha) S)^{-1} H),
    S = D_hat^{-1/2} A_hat D_hat^{-1/2},   A_hat = A + I

`alpha` is the teleport probability: at each step a random walk
restarts at its root node with probability `alpha` instead of
following an edge, so influence decays with distance and every node
keeps a fixed share of its own prediction. That is what allows a
large, adjustable neighbourhood without over-smoothing (section 10):
`alpha` sets the reach, independently of the MLP's depth.

The exact propagation matrix above (PPNP) is dense, so APPNP
approximates it with `k` steps of power iteration — each step is one
sparse propagation plus a teleport back to `H`:

    Z^(0) = H,   Z^(t+1) = (1 - alpha) S Z^(t) + alpha H

The paper uses `alpha = 0.1` and `k = 10`. Propagation has no
parameters, but gradients flow through it into the MLP, so the model
still trains end to end. Smaller `alpha` (or larger `k`, up to
convergence) reaches further; `alpha = 1` or `k = 0` switches the
graph off entirely and leaves a plain MLP.

As in sections 02 and 07, normalisation weights are computed per edge
and each propagation step is one `index_add_` over the edge list — no
dense adjacency. The module also includes `ppnp_exact`, the dense
closed form, purely so the test can check that power iteration
converges to it on a small graph.

## Run

```bash
python 08_appnp/test_appnp.py
```
