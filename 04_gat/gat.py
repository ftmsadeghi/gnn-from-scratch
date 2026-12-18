"""Graph Attention Network (Veličković et al., 2018), from scratch.

GCN weights every neighbour by a fixed function of the degrees; GAT instead
*learns* how much each neighbour matters. For an edge u -> v, a small
attention mechanism scores the pair of transformed features, the scores are
normalised over v's neighbourhood with a softmax, and the output is the
attention-weighted sum of neighbour features:

    e_vu   = LeakyReLU(a^T [W h_v || W h_u])
    alpha  = softmax over u in N(v) of e_vu
    h_v'   = sum_u alpha_vu * W h_u

Several attention heads run in parallel and are concatenated (or averaged in
the final layer), which stabilises training. Self-loops are added by
default, so a node also attends to itself, as in the paper.

No dense adjacency is built: the per-node softmax and the weighted sum use
index_reduce_ / index_add_ over the edge list.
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


class GATConv(nn.Module):
    """One multi-head graph attention layer."""

    def __init__(self, in_dim, out_dim, heads=1, concat=True,
                 negative_slope=0.2, dropout=0.0, add_self_loops=True,
                 bias=True):
        super().__init__()
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        # One shared linear map; its output is split across heads.
        self.lin = nn.Linear(in_dim, heads * out_dim, bias=False)
        # Attention vector a, split into the "target" and "source" halves:
        # a^T [W h_v || W h_u] = att_dst . W h_v + att_src . W h_u.
        self.att_src = nn.Parameter(torch.empty(heads, out_dim))
        self.att_dst = nn.Parameter(torch.empty(heads, out_dim))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        out_total = heads * out_dim if concat else out_dim
        self.bias = nn.Parameter(torch.zeros(out_total)) if bias else None

    def forward(self, x, edge_index, return_attention_weights=False):
        num_nodes = x.size(0)
        if self.add_self_loops:
            loops = torch.arange(num_nodes, device=edge_index.device)
            edge_index = torch.cat(
                [edge_index, torch.stack([loops, loops])], dim=1)
        src, dst = edge_index

        # (num_nodes, heads, out_dim)
        wh = self.lin(x).view(num_nodes, self.heads, -1)

        # Attention scores, one per edge and head.
        score_src = (wh[src] * self.att_src).sum(dim=-1)  # (edges, heads)
        score_dst = (wh[dst] * self.att_dst).sum(dim=-1)
        scores = nn.functional.leaky_relu(score_src + score_dst,
                                          self.negative_slope)
        alpha = segment_softmax(scores, dst, num_nodes)
        alpha = nn.functional.dropout(alpha, p=self.dropout,
                                      training=self.training)

        # Weighted sum of source features into each destination.
        msg = wh[src] * alpha.unsqueeze(-1)  # (edges, heads, out_dim)
        out = torch.zeros_like(wh)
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


class GAT(nn.Module):
    """Two-layer GAT for node classification, as in the paper's Cora setup:
    multi-head with concatenation and ELU, then a single averaged head."""

    def __init__(self, in_dim, hidden_dim, out_dim, heads=8, dropout=0.6):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads, concat=True,
                             dropout=dropout)
        self.conv2 = GATConv(heads * hidden_dim, out_dim, heads=1,
                             concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        x = nn.functional.elu(self.conv1(x, edge_index))
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)
