# 12 — Positional encodings (Laplacian PE, RWSE)

Message passing is permutation-equivariant: two nodes with the same
features and the same neighbourhood structure get identical
representations, wherever in the graph they sit. Transformers fix
the analogous problem on sequences with positional encodings, and
graph models borrow the idea — compute a fixed, structure-derived
vector per node and add it, through a learned projection, to the
node features before the main layers. This section implements the
two standard choices.

**Laplacian positional encoding** (Dwivedi et al., 2020,
*Benchmarking Graph Neural Networks*) takes the eigenvectors of the
graph Laplacian belonging to its smallest non-trivial eigenvalues —
the graph analogue of the low-frequency Fourier basis on a line.
The first eigenvector (eigenvalue 0) is dropped; the next ones vary
smoothly over the graph, so nearby nodes get similar encodings and
distant nodes different ones. Two caveats are intrinsic: an
eigenvector is only defined up to sign, and eigenvectors sharing an
eigenvalue only up to rotation within their subspace. Here each
column's sign is canonicalised (its largest-magnitude entry made
positive) for reproducibility, and `random_sign_flip` provides the
usual training-time augmentation so a model cannot overfit to an
arbitrary sign choice. Asking for more columns than the graph has
non-trivial eigenvectors zero-pads the output.

**Random-walk structural encoding** (RWSE; Dwivedi et al., 2022)
records something different: for each node `i` and walk length
`t = 1..K`, the probability that a random walk starting at `i` is
back at `i` after `t` steps — the diagonal of `P^t` for the
transition matrix `P = D⁻¹A`. It describes the *local* structure
around a node rather than its global position: odd columns vanish
on bipartite graphs, a large `t = 3` entry means many triangles,
and an isolated node is all zeros. It has no sign ambiguity.

`PositionalEncoding` combines both: a small MLP projects the
concatenated encodings to the feature width and adds the result to
the node features, exactly as sinusoidal encodings are added to
token embeddings. Either encoding can be switched off by setting
its width to 0.

Edges are treated as undirected (the adjacency is symmetrised and
self-loops removed), and everything is dense — fine for the small
graphs here; on large graphs the Laplacian eigenvectors come from
sparse eigensolvers and RWSE from sparse propagation instead.

## Run

```bash
python 12_positional_encodings/test_positional_encodings.py
```
