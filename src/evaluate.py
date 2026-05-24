"""Cold-start retrieval and leave-one-out top-k recall (with bootstrap CI)."""

import random

import torch

from src.train import _build_edge_index_dict, _cuisine_lookups


@torch.no_grad()
def cold_start_neighbours(model, g, top_k=3):
    """For each novel protein, return its nearest labelled ingredients."""
    model.eval()
    device = torch.device("cpu")
    edge_index_dict = _build_edge_index_dict(g, device)
    h = model(edge_index_dict)
    h_ing = h["ingredient"]

    ing_names = g.node_name["ingredient"]
    cui_names = g.node_name["cuisine"]
    ing_to_cui, _ = _cuisine_lookups(g)

    labelled_idx = list(ing_to_cui.keys())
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
                "cuisine":    cui_names[ing_to_cui[real_idx]],
                "similarity": float(s),
            })
        results[novel] = neighbours
    return results


@torch.no_grad()
def leave_one_out_recall(model, g, k=3, n_bootstrap=500, seed=42):
    """Leave-one-out cuisine retrieval over labelled ingredients.

    For each labelled ingredient q, drop it from the pool, find the top-k
    distinct cuisines amongst its nearest neighbours by cosine similarity,
    and check whether q's true cuisine is in that list. The bootstrap CI
    is a percentile interval over n_bootstrap resamples of the
    per-ingredient hit/miss vector.
    """
    rng = random.Random(seed)
    model.eval()
    device = torch.device("cpu")
    edge_index_dict = _build_edge_index_dict(g, device)
    h = model(edge_index_dict)
    h_ing = h["ingredient"]
    ing_to_cui, _ = _cuisine_lookups(g)

    labelled = list(ing_to_cui.keys())
    hits = []
    for q in labelled:
        pool = [p for p in labelled if p != q]
        pool_emb = h_ing[torch.tensor(pool, dtype=torch.long)]
        sims = (h_ing[q].unsqueeze(0) @ pool_emb.t()).squeeze(0)
        # Pull more than k candidates so we can dedupe cuisines and still
        # have k distinct ones to compare against the true label.
        topk = torch.topk(sims, k=min(k * 2, sims.size(0)))
        seen = []
        for p in topk.indices.tolist():
            c = ing_to_cui[pool[p]]
            if c not in seen:
                seen.append(c)
            if len(seen) >= k:
                break
        hits.append(1 if ing_to_cui[q] in seen else 0)

    point = sum(hits) / len(hits)
    boots = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(hits) for _ in hits]
        boots.append(sum(sample) / len(sample))
    boots.sort()
    lo = boots[int(0.025 * n_bootstrap)]
    hi = boots[int(0.975 * n_bootstrap)]
    return {"top_k": k, "recall": point, "ci95_low": lo, "ci95_high": hi, "n": len(hits)}
