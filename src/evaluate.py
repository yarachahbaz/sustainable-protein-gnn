"""Cold-start cuisine retrieval and LOO top-k recall with bootstrap CI."""

from __future__ import annotations

import random

import torch

from src.train import _build_edge_index_dict, _cuisine_groups


@torch.no_grad()
def cold_start_neighbours(model, g, top_k=3):
    model.eval()
    device = torch.device("cpu")
    ei = _build_edge_index_dict(g, device)
    h = model(ei)
    h_ing = h["ingredient"]

    ing_names = g.node_name["ingredient"]
    cui_names = g.node_name["cuisine"]
    ing2cui, _ = _cuisine_groups(g)

    labelled_idx = list(ing2cui.keys())
    labelled_emb = h_ing[torch.tensor(labelled_idx, dtype=torch.long)]

    results = {}
    for novel in g.novel_ingredients:
        n_idx = g.node_id["ingredient"][novel]
        sims = (h_ing[n_idx].unsqueeze(0) @ labelled_emb.t()).squeeze(0)
        topk = torch.topk(sims, k=min(top_k, sims.size(0)))
        neighbours = []
        for s, p in zip(topk.values.tolist(), topk.indices.tolist()):
            real_idx = labelled_idx[p]
            neighbours.append({
                "ingredient": ing_names[real_idx],
                "cuisine":    cui_names[ing2cui[real_idx]],
                "similarity": float(s),
            })
        results[novel] = neighbours
    return results


@torch.no_grad()
def leave_one_out_recall(model, g, k=3, n_bootstrap=500, seed=42):
    """Leave-one-out cuisine retrieval on labelled ingredients.

    For each labelled ingredient, hide it from the pool and check whether
    its correct cuisine is in the top-k cuisines of its nearest neighbours.
    Bootstrap percentile CI on the recall.
    """
    rng = random.Random(seed)
    model.eval()
    device = torch.device("cpu")
    ei = _build_edge_index_dict(g, device)
    h = model(ei)
    h_ing = h["ingredient"]
    ing2cui, _ = _cuisine_groups(g)

    labelled = list(ing2cui.keys())
    hits = []
    for q in labelled:
        pool = [p for p in labelled if p != q]
        pool_emb = h_ing[torch.tensor(pool, dtype=torch.long)]
        sims = (h_ing[q].unsqueeze(0) @ pool_emb.t()).squeeze(0)
        topk = torch.topk(sims, k=min(k * 2, sims.size(0)))
        seen = []
        for p in topk.indices.tolist():
            c = ing2cui[pool[p]]
            if c not in seen:
                seen.append(c)
            if len(seen) >= k:
                break
        hits.append(1 if ing2cui[q] in seen else 0)

    point = sum(hits) / len(hits)
    boots = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(hits) for _ in hits]
        boots.append(sum(sample) / len(sample))
    boots.sort()
    lo = boots[int(0.025 * n_bootstrap)]
    hi = boots[int(0.975 * n_bootstrap)]
    return {"top_k": k, "recall": point, "ci95_low": lo, "ci95_high": hi, "n": len(hits)}
