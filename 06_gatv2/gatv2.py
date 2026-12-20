"""Graph Attention Network v2 (Brody et al., 2022), from scratch.

GAT (section 04) looks like it scores each (target, source) pair, but
Brody et al. showed its attention is actually *static*: the ranking of
a node's neighbours does not depend on the node doing the attending.
The reason is the order of operations in the score

    e_vu = LeakyReLU(a^T [W h_v || W h_u])
         = LeakyReLU(a_dst . W h_v + a_src . W h_u).

For a fixed target v, the term a_dst . W h_v is the same for every
neighbour u, and LeakyReLU is monotone, so neighbours are ranked by
a_src . W h_u alone -- one global ranking, shared by every query node.
The best-attended neighbour is the same no matter who asks.

GATv2 fixes this by applying the non-linearity *before* the attention
vector, making the score a genuine function of the pair:

    e_vu   = a^T LeakyReLU(W [h_v || h_u])
           = a^T LeakyReLU(W_dst h_v + W_src h_u)
    alpha  = softmax over u in N(v) of e_vu
    h_v'   = sum_u alpha_vu * W_src h_u

Now the ranking can flip with the query: a neighbour that matters most
to one node need not matter most to another. This is *dynamic*
attention, the same property standard Transformer attention has. The
test file contains a small example where the ranking does flip, which
no GAT layer can reproduce.

As in section 04, several heads run in parallel (concatenated in hidden
layers, averaged in the final layer), self-loops are added by default,
and the per-node softmax and weighted sum use index_reduce_ /
index_add_ over the edge list -- no dense adjacency. Pass
``return_attention_weights=True`` to inspect the learned ``alpha``.
"""
import torch
import torch.nn as nn


def segment_softmax(scores, dst, num_nodes):
    """Softmax of edge ``scores`` grouped by destination node.

    ``scores`` has shape (num_edges, heads); the result has the same shape
    and sums to 1 over the incoming edges of every node, per head.
    """
    heads = scores.size(1)
    # Subtract the per-group max first, for numerical stability.
    max_per_node = torch.full((num_nodes, heads), float("-inf"),
                              device=scores.device, dtype=scores.dtype)
    max_per_node.index_reduce_(0, dst, scores, "amax", include_self=False)
    max_per_node = torch.where(torch.isinf(max_per_node),
                               torch.zeros_like(max_per_node), max_per_node)
    exp = torch.exp(scores - max_per_node[dst])
    denom = torch.zeros(num_nodes, heads, device=scores.device,
                        dtype=scores.dtype)
    denom.index_add_(0, dst, exp)
    return exp / denom[dst].clamp(min=1e-16)


class GATv2Conv(nn.Module):
    """One multi-head GATv2 layer with dynamic attention."""

    def __init__(self, in_dim, out_dim, heads=1, concat=True,
                 negative_slope=0.2, dropout=0.0, add_self_loops=True,
                 share_weights=False, bias=True):
        super().__init__()
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        # W [h_v || h_u] = W_dst h_v + W_src h_u, so the pair transform
        # is two linear maps. Their outputs are split across heads.
        # With share_weights=True both roles use one map, as in GAT.
        self.lin_dst = nn.Linear(in_dim, heads * out_dim, bias=False)
        if share_weights:
            self.lin_src = self.lin_dst
        else:
            self.lin_src = nn.Linear(in_dim, heads * out_dim, bias=False)
        # Attention vector a, applied *after* the non-linearity -- this
        # ordering is the whole difference from GAT.
        self.att = nn.Parameter(torch.empty(heads, out_dim))
        nn.init.xavier_uniform_(self.att)
        out_total = heads * out_dim if concat else out_dim
        self.bias = nn.Parameter(torch.zeros(out_total)) if bias else None

    def forward(self, x, edge_index, return_attention_weights=False):
        num_nodes = x.size(0)
        if self.add_self_loops:
            loops = torch.arange(num_nodes, device=edge_index.device)
            edge_index = torch.cat(
                [edge_index, torch.stack([loops, loops])], dim=1)
        src, dst = edge_index

        # (num_nodes, heads, out_dim) each.
        h_dst = self.lin_dst(x).view(num_nodes, self.heads, -1)
        h_src = self.lin_src(x).view(num_nodes, self.heads, -1)

        # Dynamic attention scores, one per edge and head: the pair is
        # mixed by LeakyReLU before a collapses it to a scalar.
        pair = nn.functional.leaky_relu(h_dst[dst] + h_src[src],
                                        self.negative_slope)
        scores = (pair * self.att).sum(dim=-1)  # (edges, heads)
        alpha = segment_softmax(scores, dst, num_nodes)
        alpha = nn.functional.dropout(alpha, p=self.dropout,
                                      training=self.training)

        # Weighted sum of source features into each destination.
        msg = h_src[src] * alpha.unsqueeze(-1)  # (edges, heads, out_dim)
        out = torch.zeros_like(h_src)
        out.index_add_(0, dst, msg)

        if self.concat:
            out = out.reshape(num_nodes, -1)
        else:
            out = out.mean(dim=1)
        if self.bias is not None:
            out = out + self.bias
        if return_attention_weights:
            return out, (edge_index, alpha)
        return out


class GATv2(nn.Module):
    """Two-layer GATv2 for node classification, mirroring section 04's
    GAT: multi-head with concatenation and ELU, then a single averaged
    head."""

    def __init__(self, in_dim, hidden_dim, out_dim, heads=8, dropout=0.6):
        super().__init__()
        self.conv1 = GATv2Conv(in_dim, hidden_dim, heads=heads, concat=True,
                               dropout=dropout)
        self.conv2 = GATv2Conv(heads * hidden_dim, out_dim, heads=1,
                               concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        x = nn.functional.elu(self.conv1(x, edge_index))
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)
