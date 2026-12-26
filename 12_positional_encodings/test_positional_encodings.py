import math

import torch
from positional_encodings import (PositionalEncoding,
                                  laplacian_positional_encoding,
                                  normalized_laplacian,
                                  random_sign_flip,
                                  random_walk_matrix,
                                  random_walk_structural_encoding)

# Path 0-1-2, each undirected edge listed once (the implementation
# symmetrises). Its normalised Laplacian has eigenvalues 0, 1, 2;
# dropping the trivial eigenvector leaves, up to sign,
# (1, 0, -1)/sqrt(2) and (-1, sqrt(2), -1)/2.
path = torch.tensor([[0, 1], [1, 2]])
pe = laplacian_positional_encoding(path, 3, k=2)
assert pe.shape == (3, 2)
s = 1.0 / math.sqrt(2.0)
assert torch.allclose(pe.abs(), torch.tensor([[s, 0.5],
                                              [0.0, s],
                                              [s, 0.5]]), atol=1e-6)
# The two ends sit at opposite extremes of the first coordinate and
# the middle node in between; the second coordinate separates the
# middle from the ends (its unique largest entry is canonicalised
# to be positive).
assert pe[0, 0] * pe[2, 0] < 0
assert abs(pe[1, 0].item()) < 1e-6
assert pe[1, 1] > 0 and pe[0, 1] < 0 and pe[2, 1] < 0
# The columns really are eigenvectors for eigenvalues 1 and 2, and
# they are orthonormal.
lap = normalized_laplacian(path, 3)
assert torch.allclose(lap @ pe, pe * torch.tensor([1.0, 2.0]),
                      atol=1e-6)
assert torch.allclose(pe.t() @ pe, torch.eye(2), atol=1e-6)

# Listing edges in both directions, and adding a self-loop, changes
# nothing: the adjacency is symmetrised and self-loops are removed.
path_both = torch.tensor([[0, 1, 1, 2, 0], [1, 0, 2, 1, 0]])
assert torch.allclose(
    laplacian_positional_encoding(path_both, 3, k=2), pe, atol=1e-6)

# The unnormalised Laplacian D - A of the path has eigenvalues
# 0, 1, 3 with the same first non-trivial eigenvector.
pe_unnorm = laplacian_positional_encoding(path, 3, k=2,
                                          normalized=False)
adj = torch.tensor([[0.0, 1.0, 0.0],
                    [1.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0]])
lap_unnorm = torch.diag(adj.sum(dim=1)) - adj
assert torch.allclose(lap_unnorm @ pe_unnorm,
                      pe_unnorm * torch.tensor([1.0, 3.0]), atol=1e-6)

# Cycle of 4: eigenvalues 0, 1, 1, 2. The eigenvalue-1 eigenspace is
# two-dimensional, so individual columns are only defined up to
# rotation -- check the basis-independent facts instead: three
# orthonormal columns, each orthogonal to the constant vector (the
# trivial eigenvector of a regular graph).
cycle = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
pe_cycle = laplacian_positional_encoding(cycle, 4, k=3)
assert torch.allclose(pe_cycle.t() @ pe_cycle, torch.eye(3),
                      atol=1e-6)
assert torch.allclose(pe_cycle.sum(dim=0), torch.zeros(3), atol=1e-6)
# With only the two lowest-frequency coordinates, opposite nodes
# are the farthest apart in the encoding and neighbours closer:
# the encoding really does reflect position on the cycle. (With
# all three coordinates every pair is equidistant, since the rows
# then form a regular tetrahedron.)
dist = torch.cdist(pe_cycle[:, :2], pe_cycle[:, :2])
assert dist[0, 2] > dist[0, 1] and dist[0, 2] > dist[0, 3]

# Asking for more columns than the graph has non-trivial
# eigenvectors zero-pads; a single isolated node encodes as zeros.
pe_padded = laplacian_positional_encoding(path, 3, k=5)
assert pe_padded.shape == (3, 5)
assert torch.equal(pe_padded[:, 2:], torch.zeros(3, 3))
single = torch.empty(2, 0, dtype=torch.long)
assert torch.equal(laplacian_positional_encoding(single, 1, k=3),
                   torch.zeros(1, 3))
assert laplacian_positional_encoding(path, 3, k=0).shape == (3, 0)

# Sign flips change nothing but the sign of each column.
generator = torch.Generator().manual_seed(0)
flipped = random_sign_flip(torch.ones(2, 64), generator=generator)
assert torch.equal(flipped.abs(), torch.ones(2, 64))
assert set(flipped[0].tolist()) == {-1.0, 1.0}
assert torch.equal(flipped[0], flipped[1])  # one sign per column

# RWSE on the path: a walk from an end returns after 2 steps with
# probability 1/2 (it must go to the middle, then choose this end),
# from the middle with probability 1. Odd-length returns are
# impossible -- the path is bipartite.
rwse = random_walk_structural_encoding(path, 3, walk_length=4)
assert torch.allclose(rwse, torch.tensor([[0.0, 0.5, 0.0, 0.5],
                                          [0.0, 1.0, 0.0, 1.0],
                                          [0.0, 0.5, 0.0, 0.5]]),
                      atol=1e-6)

# A triangle is not bipartite: 3-step returns have probability 1/4,
# which is exactly how RWSE detects triangles around a node.
triangle = torch.tensor([[0, 1, 2], [1, 2, 0]])
rwse_tri = random_walk_structural_encoding(triangle, 3, walk_length=4)
expected_row = torch.tensor([0.0, 0.5, 0.25, 0.375])
assert torch.allclose(rwse_tri, expected_row.repeat(3, 1), atol=1e-6)

# Star with centre 0: the centre always returns in 2 steps, a leaf
# returns only if the centre sends the walk back to that leaf (1/3).
star = torch.tensor([[0, 0, 0], [1, 2, 3]])
rwse_star = random_walk_structural_encoding(star, 4, walk_length=3)
assert torch.allclose(rwse_star[:, 1],
                      torch.tensor([1.0, 1.0 / 3.0, 1.0 / 3.0,
                                    1.0 / 3.0]), atol=1e-6)
assert torch.equal(rwse_star[:, [0, 2]], torch.zeros(4, 2))

# The transition matrix is row-stochastic, except that an isolated
# node's row (and its whole RWSE) is zero: the walk dies there.
edge_plus_isolated = torch.tensor([[0], [1]])
trans = random_walk_matrix(edge_plus_isolated, 3)
assert torch.allclose(trans.sum(dim=1), torch.tensor([1.0, 1.0, 0.0]))
rwse_iso = random_walk_structural_encoding(edge_plus_isolated, 3,
                                           walk_length=3)
assert torch.allclose(rwse_iso, torch.tensor([[0.0, 1.0, 0.0],
                                              [0.0, 1.0, 0.0],
                                              [0.0, 0.0, 0.0]]),
                      atol=1e-6)
assert random_walk_structural_encoding(path, 3, 0).shape == (3, 0)

# The encoder adds a learned projection of both encodings to the
# features; gradients reach the projection, and either encoding can
# be used on its own.
torch.manual_seed(0)
encoder = PositionalEncoding(feature_dim=6, pe_dim=2, rwse_steps=4)
x = torch.randn(4, 6)
out = encoder(x, cycle)
assert out.shape == (4, 6)
assert torch.isfinite(out).all()
out.sum().backward()
assert encoder.proj[0].weight.grad is not None
assert encoder.proj[0].weight.grad.abs().sum() > 0
for kwargs in ({"pe_dim": 3, "rwse_steps": 0},
               {"pe_dim": 0, "rwse_steps": 3}):
    only = PositionalEncoding(feature_dim=6, **kwargs)
    assert only(x, cycle).shape == (4, 6)
# In eval mode the sign-flip augmentation is off, so the encoder is
# deterministic; in train mode it still produces finite output.
flipping = PositionalEncoding(6, pe_dim=2, rwse_steps=2,
                              sign_flip=True)
flipping.eval()
assert torch.equal(flipping(x, cycle), flipping(x, cycle))
flipping.train()
assert torch.isfinite(flipping(x, cycle)).all()

# Invalid arguments are rejected.
for make in (lambda: laplacian_positional_encoding(path, 3, k=-1),
             lambda: laplacian_positional_encoding(path, 2, k=1),
             lambda: random_walk_structural_encoding(path, 3, -1),
             lambda: PositionalEncoding(6, pe_dim=0, rwse_steps=0),
             lambda: PositionalEncoding(0),
             lambda: PositionalEncoding(6, pe_dim=-1)):
    try:
        make()
        raise AssertionError("expected ValueError")
    except ValueError:
        pass

print("Positional encoding tests passed")
