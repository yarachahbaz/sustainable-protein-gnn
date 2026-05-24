"""HAN-style heterogeneous attention network plus an InfoNCE head.

Per-relation linear message passing with mean aggregation at the
destination, then attention pooling across the per-relation aggregates
for each node. Single-hop simplification of HAN. Pure PyTorch.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationConv(nn.Module):
    """Linear projection of source features + mean aggregation at destination."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x_src, edge_index, n_dst):
        # edge_index is (2, E): row 0 = src ids, row 1 = dst ids
        msgs = self.proj(x_src)
        out = torch.zeros(n_dst, msgs.size(1), device=msgs.device)
        deg = torch.zeros(n_dst, device=msgs.device)
        src, dst = edge_index[0], edge_index[1]
        out.index_add_(0, dst, msgs[src])
        deg.index_add_(0, dst, torch.ones(src.size(0), device=msgs.device))
        deg = deg.clamp(min=1.0).unsqueeze(1)
        return out / deg


class SemanticAttention(nn.Module):
    """Attention over a stack of per-relation embeddings.

    Input: (N, R, D). Output: (N, D).
    """

    def __init__(self, dim, hidden=64):
        super().__init__()
        self.q = nn.Linear(dim, hidden)
        self.v = nn.Linear(hidden, 1, bias=False)

    def forward(self, z):
        scores = self.v(torch.tanh(self.q(z))).squeeze(-1)     # (N, R)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)   # (N, R, 1)
        return (weights * z).sum(dim=1)


class HeteroAttentionNet(nn.Module):
    """One layer of heterogeneous attention message passing.

    For every forward relation we also add a reverse so destination
    types receive messages too.
    """

    def __init__(self, node_counts, edge_types, embed_dim=64):
        super().__init__()
        self.embed_dim = embed_dim
        self.node_types = list(node_counts.keys())

        self.embeddings = nn.ModuleDict(
            {t: nn.Embedding(n, embed_dim) for t, n in node_counts.items()}
        )

        self.relations = []
        for st, rel, dt in edge_types:
            self.relations.append((st, rel, dt))
            self.relations.append((dt, f"rev_{rel}", st))

        self.convs = nn.ModuleDict(
            {f"{st}__{rel}__{dt}": RelationConv(embed_dim, embed_dim)
             for st, rel, dt in self.relations}
        )

        self.sem_attn = nn.ModuleDict(
            {t: SemanticAttention(embed_dim) for t in node_counts}
        )

        for emb in self.embeddings.values():
            nn.init.xavier_uniform_(emb.weight)

    def forward(self, edge_index_dict):
        x = {t: emb.weight for t, emb in self.embeddings.items()}
        per_type_msgs = {t: [] for t in self.node_types}

        for st, rel, dt in self.relations:
            key = f"{st}__{rel}__{dt}"
            if rel.startswith("rev_"):
                fwd_rel = rel[len("rev_"):]
                fwd_ei = edge_index_dict[(dt, fwd_rel, st)]
                ei = torch.stack([fwd_ei[1], fwd_ei[0]], dim=0)
            else:
                ei = edge_index_dict[(st, rel, dt)]
            out = self.convs[key](x[st], ei, x[dt].size(0))
            per_type_msgs[dt].append(out)

        new_x = {}
        for t in self.node_types:
            if per_type_msgs[t]:
                stacked = torch.stack(per_type_msgs[t], dim=1)
                agg = self.sem_attn[t](stacked)
                new_x[t] = F.normalize(x[t] + agg, dim=-1)
            else:
                new_x[t] = F.normalize(x[t], dim=-1)
        return new_x


class CuisineHead(nn.Module):
    """Linear head from ingredient embedding to cuisine logits."""

    def __init__(self, embed_dim, n_cuisines):
        super().__init__()
        self.proj = nn.Linear(embed_dim, n_cuisines)

    def forward(self, h_ing):
        return self.proj(h_ing)


def info_nce_loss(anchor, positive, temperature=0.1):
    # anchor, positive: (B, D), already L2-normalised
    logits = anchor @ positive.t() / temperature
    labels = torch.arange(anchor.size(0), device=anchor.device)
    return F.cross_entropy(logits, labels)
