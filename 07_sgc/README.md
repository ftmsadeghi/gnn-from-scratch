# 07 — SGC

SGC (Wu et al., 2019, *Simplifying Graph Convolutional Networks*) asks
how much of a GCN (section 02) is actually doing the work. A K-layer GCN
interleaves propagation with non-linearities and a fresh weight matrix
per layer:

    H^(l+1) = sigma(S H^(l) W^(l)),   S = D_hat^{-1/2} A_hat D_hat^{-1/2}

Removing the non-linearities between layers and collapsing all the
weight matrices into one Theta barely changes accuracy on citation
benchmarks — and what remains is strikingly simple:

    Z = softmax(S^K X Theta)

Propagation `S^K X` depends on no parameter at all, so it is
**precomputed once** for the whole graph; training then reduces to
logistic regression on the smoothed features. That is the practical
payoff: no per-epoch message passing, and the model has a single weight
matrix no matter how many hops it sees.

`K` is the only structural choice — how many hops each node's features
are averaged over. `K = 0` ignores the graph (plain logistic regression
on `X`); small `K` (the paper uses 2) mixes in the local neighbourhood;
large `K` over-smooths, which section 10 looks at properly. The test
file checks the `K = 0` case, one propagation step against a hand
computation, that precomputing propagation gives identical logits, and
that repeated propagation really does make distant nodes look alike.

As in section 02, normalisation weights are computed per edge and each
propagation step is one `index_add_` over the edge list — no dense
adjacency.

## Run

```bash
python 07_sgc/test_sgc.py
```
