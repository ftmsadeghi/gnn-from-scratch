import torch
from graph_pooling import (DiffPool, TopKPooling, coarsen,
                           dense_adjacency, diffpool_loss,
                           global_add_pool, global_max_pool,
                           global_mean_pool)

# Global readouts on two graphs: nodes {0, 1} and {2, 3, 4}.
x = torch.tensor([[1.0, 2.0], [3.0, 0.0],
                  [0.0, 1.0], [2.0, 2.0], [4.0, -1.0]])
batch = torch.tensor([0, 0, 1, 1, 1])
assert torch.allclose(global_mean_pool(x, batch),
                      torch.tensor([[2.0, 1.0], [2.0, 2.0 / 3.0]]))
assert torch.allclose(global_add_pool(x, batch),
                      torch.tensor([[4.0, 2.0], [6.0, 2.0]]))
assert torch.allclose(global_max_pool(x, batch),
                      torch.tensor([[3.0, 2.0], [4.0, 2.0]]))
# No batch vector: the whole input is a single graph.
assert global_mean_pool(x).shape == (1, 2)
assert torch.allclose(global_add_pool(x), x.sum(dim=0, keepdim=True))

# TopK by hand. With p = (1, 0) the scores are just the first
# feature column, so ratio 0.5 on 5 nodes keeps ceil(2.5) = 3 nodes:
# 3 (score 4), 1 (score 3) and 2 (score 2), in that order. Kept
# features are gated by sigmoid(score).
torch.manual_seed(0)
pool = TopKPooling(2, ratio=0.5)
with torch.no_grad():
    pool.proj.copy_(torch.tensor([1.0, 0.0]))
nodes = torch.tensor([[0.0, 10.0], [3.0, 10.0], [2.0, 10.0],
                      [-1.0, 10.0], [4.0, 10.0]])
# Path 0-1-2-3-4, both directions.
edges = [(i, i + 1) for i in range(4)] + [(i + 1, i) for i in range(4)]
edge_index = torch.tensor(edges).t()
x_pooled, edge_pooled, perm, scores = pool(nodes, edge_index)
assert perm.tolist() == [4, 1, 2]
assert torch.allclose(scores, torch.tensor([4.0, 3.0, 2.0]))
gate = torch.sigmoid(scores).unsqueeze(1)
assert torch.allclose(x_pooled, nodes[perm] * gate)
# Only the 1-2 edge survives (both ends kept); node 4's neighbour 3
# was dropped. In pooled ids (4->0, 1->1, 2->2) it is 1<->2.
assert sorted(map(tuple, edge_pooled.t().tolist())) == [(1, 2), (2, 1)]

# ratio = 1 keeps every node, still ordered by score, and no edge
# is lost; a tiny ratio still keeps at least one node.
x_all, edge_all, perm_all, _ = TopKPooling(2, ratio=1.0)(nodes,
                                                         edge_index)
assert sorted(perm_all.tolist()) == list(range(5))
assert edge_all.size(1) == edge_index.size(1)
assert TopKPooling(2, ratio=0.01)(nodes, edge_index)[0].size(0) == 1

# Gradients reach the projection vector through the sigmoid gate.
pool.zero_grad()
pool(nodes, edge_index)[0].sum().backward()
assert pool.proj.grad is not None
assert pool.proj.grad.abs().sum() > 0

# Coarsening by hand: nodes {0, 1} -> cluster 0, node 2 -> cluster
# 1, with node 1 split evenly. X' rows are assignment-weighted sums
# and A' counts (weighted) edges between clusters.
features = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
assignment = torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
path = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
adj = dense_adjacency(path, 3)
assert torch.equal(adj, torch.tensor([[0.0, 1.0, 0.0],
                                      [1.0, 0.0, 1.0],
                                      [0.0, 1.0, 0.0]]))
x_coarse, adj_coarse = coarsen(features, adj, assignment)
assert torch.allclose(x_coarse,
                      torch.tensor([[1.0, 1.0], [3.0, 4.0]]))
assert torch.allclose(adj_coarse, torch.ones(2, 2))
# A crisp assignment that respects the communities (two triangles,
# one cluster each) beats a blurry uniform one on the aux loss.
tri = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
tri += [(v, u) for u, v in tri]
tri_adj = dense_adjacency(torch.tensor(tri).t(), 6)
crisp = torch.tensor([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3)
blurry = torch.full((6, 2), 0.5)
assert diffpool_loss(tri_adj, crisp) < diffpool_loss(tri_adj, blurry)
assert diffpool_loss(tri_adj, crisp) >= 0

# DiffPool end to end on the two-triangle graph: shapes, assignment
# rows are distributions, the coarsened adjacency of an undirected
# graph stays symmetric and non-negative, and gradients flow into
# both GCNs.
torch.manual_seed(0)
diff_pool = DiffPool(in_dim=4, hidden_dim=8, num_clusters=2)
graph_x = torch.randn(6, 4)
tri_edges = torch.tensor(tri).t()
x_coarse, adj_coarse, assignment, aux = diff_pool(graph_x, tri_edges)
assert x_coarse.shape == (2, 8)
assert adj_coarse.shape == (2, 2)
assert assignment.shape == (6, 2)
assert torch.allclose(assignment.sum(dim=1), torch.ones(6), atol=1e-6)
assert (assignment >= 0).all()
assert torch.allclose(adj_coarse, adj_coarse.t(), atol=1e-6)
assert (adj_coarse >= -1e-6).all()
assert torch.isfinite(aux)
(x_coarse.sum() + aux).backward()
assert diff_pool.embed.lin1.weight.grad is not None
assert diff_pool.assign.lin1.weight.grad is not None

# Invalid hyperparameters are rejected.
for make in (lambda: TopKPooling(2, ratio=0.0),
             lambda: TopKPooling(2, ratio=1.5),
             lambda: TopKPooling(0),
             lambda: DiffPool(4, 8, num_clusters=0),
             lambda: global_mean_pool(x, torch.tensor([0, 1]))):
    try:
        make()
        raise AssertionError("expected ValueError")
    except ValueError:
        pass

print("Graph pooling tests passed")
