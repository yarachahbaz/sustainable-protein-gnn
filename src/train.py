"""Training: supervised cuisine CE + InfoNCE over same-cuisine pairs.

Novel proteins are excluded from both losses so we can use them for
cold-start retrieval at evaluation time.
"""

from __future__ import annotations

import random
from collections import defaultdict

import torch
import torch.nn.functional as F

from src.model import CuisineHead, HeteroAttentionNet, info_nce_loss


def _build_edge_index_dict(g, device):
    out = {}
    for et, edges in g.edges.items():
        if not edges:
            continue
        src = torch.tensor([s for s, _ in edges], dtype=torch.long, device=device)
        dst = torch.tensor([d for _, d in edges], dtype=torch.long, device=device)
        out[et] = torch.stack([src, dst], dim=0)
    return out


def _ingredient_cuisine_pairs(g):
    return list(g.edges.get(("ingredient", "belongs_to", "cuisine"), []))


def _cuisine_groups(g):
    pairs = _ingredient_cuisine_pairs(g)
    ing2cui = {i: c for i, c in pairs}
    cui2ing = defaultdict(list)
    for i, c in pairs:
        cui2ing[c].append(i)
    return ing2cui, dict(cui2ing)


def train(g, embed_dim=64, epochs=200, lr=5e-3, seed=42, verbose=True):
    torch.manual_seed(seed)
    random.seed(seed)
    device = torch.device("cpu")

    node_counts = {t: g.n(t) for t in g.node_name}
    edge_types = list(g.edges.keys())

    model = HeteroAttentionNet(node_counts, edge_types, embed_dim=embed_dim).to(device)
    head = CuisineHead(embed_dim, n_cuisines=g.n("cuisine")).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=lr)

    ei = _build_edge_index_dict(g, device)
    ing2cui, cui2ing = _cuisine_groups(g)

    labelled_ings = list(ing2cui.keys())
    if len(labelled_ings) < 2:
        raise RuntimeError("need at least two labelled ingredients to train")

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        head.train()

        h = model(ei)
        h_ing = h["ingredient"]

        ing_idx = torch.tensor(labelled_ings, dtype=torch.long, device=device)
        cui_idx = torch.tensor([ing2cui[i] for i in labelled_ings], dtype=torch.long, device=device)
        logits = head(h_ing[ing_idx])
        sup_loss = F.cross_entropy(logits, cui_idx)

        positives = []
        for i in labelled_ings:
            siblings = [s for s in cui2ing[ing2cui[i]] if s != i]
            positives.append(random.choice(siblings) if siblings else i)
        pos_idx = torch.tensor(positives, dtype=torch.long, device=device)
        contrast_loss = info_nce_loss(h_ing[ing_idx], h_ing[pos_idx])

        loss = sup_loss + contrast_loss
        opt.zero_grad()
        loss.backward()
        opt.step()

        history.append((epoch, sup_loss.item(), contrast_loss.item()))
        if verbose and (epoch % 25 == 0 or epoch == 1):
            print(
                f"[train] epoch {epoch:03d} | sup_loss={sup_loss.item():.3f} | "
                f"contrastive_loss={contrast_loss.item():.3f}"
            )

    return model, head, history
