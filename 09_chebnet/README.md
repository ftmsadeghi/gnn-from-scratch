# 09 — ChebNet

ChebNet (Defferrard, Bresson & Vandergheynst, 2016, *Convolutional
Neural Networks on Graphs with Fast Localized Spectral Filtering*)
is where the spectral view of graph convolution becomes practical.
A spectral filter is a function of the normalised graph Laplacian

    L = I - D^{-1/2} A D^{-1/2},

applied as `g(L) X`. Computing `g(L)` naively needs the full
eigendecomposition of `L` — O(N³), dense, and not localised, so
every output can depend on every node.

ChebNet parametrises the filter as a polynomial of degree `K - 1`
in `L`, expanded in Chebyshev polynomials:

    g(L) X  ≈  sum_{k=0}^{K-1} T_k(L_tilde) X Theta_k,
    L_tilde  =  2 L / lambda_max - I

`lambda_max` is the largest eigenvalue of `L` (at most 2 for the
normalised Laplacian, and often simply set to 2); `L_tilde` rescales
the spectrum into [-1, 1], where Chebyshev polynomials behave well.
The terms come from the three-term recurrence

    T_0(z) = 1,   T_1(z) = z,   T_k(z) = 2 z T_{k-1}(z) - T_{k-2}(z),

so each `T_k(L_tilde) X` costs one sparse propagation — no
eigendecomposition, no dense matrix. Being a polynomial of degree
`K - 1` in `L`, the filter is exactly `K - 1`-hop localised: a
node's output depends only on nodes within `K - 1` hops. And unlike
stacking `K - 1` GCN layers (section 02), each hop distance gets
its own learned weight `Theta_k`, with no non-linearity in between.
GCN itself is the first-order special case: `K = 2`,
`lambda_max = 2`, and the two coefficients tied together.

There are no self-loops in the edge list here: they are already
inside `L` through the identity term. As in the earlier sections,
each propagation is one `index_add_` over the edge list.

## Run

```bash
python 09_chebnet/test_chebnet.py
```
