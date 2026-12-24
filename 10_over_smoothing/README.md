# 10 — Over-smoothing

Every propagation step in the earlier sections replaces a node's
representation by a weighted average of its neighbours'. Averaging
smooths, so repeating it many times makes all representations in a
connected component converge to one common vector (up to a
`sqrt(d_hat)` degree scaling) — the nodes become indistinguishable
and there is nothing left for a classifier to separate. This is
*over-smoothing* (Li, Han & Wu, 2018), and it is why a plain GCN
(section 02) is usually only two layers deep even though more layers
would widen the receptive field.

The standard measure is the normalised Dirichlet energy

    E(H) = 1/2 sum_{(u, v) in E} || h_u / sqrt(d_hat_u)
                                     - h_v / sqrt(d_hat_v) ||^2
         = trace(H^T (I - S) H),
    S = D_hat^{-1/2} A_hat D_hat^{-1/2},   A_hat = A + I,

which is large when neighbours look different and zero exactly when
they have collapsed. Each step `H <- S H` can only decrease `E`:
in the eigenbasis of `S`, a component with eigenvalue `lambda < 1`
shrinks by `lambda`, so its energy shrinks by `lambda^2`, and `E`
decays to zero exponentially. `propagation_history` returns every
intermediate `H` so this can be watched directly, and
`mean_cosine_similarity` shows the same collapse from the other
side — pairwise cosines tend to 1.

Two classic fixes are implemented:

- **Initial residual** — mix a fixed share of the input back in at
  every step, `H <- (1 - alpha) S H + alpha H^(0)`. This is the idea
  behind APPNP (section 08) and GCNII: propagation can run for many
  steps while each node keeps its own identity, and the energy
  settles at a positive value instead of collapsing.
- **PairNorm** (Zhao & Akoglu, 2020) — after each layer, centre the
  representations and rescale them so the total pairwise distance
  between nodes stays constant; collapsing representations get
  stretched back apart.

`DeepGCN` stacks many propagation layers with either fix switched on
or off (`alpha`, `pair_norm`), so a plain deep GCN and its repaired
versions can be compared in one model. As in the earlier sections,
propagation is one `index_add_` over the edge list — no dense
adjacency.

## Run

```bash
python 10_over_smoothing/test_over_smoothing.py
```
