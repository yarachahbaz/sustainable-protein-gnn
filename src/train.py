"""Train the heterogeneous GNN.

Two losses are summed each step:
  - cross-entropy from ingredient embedding to cuisine label, through a
    single linear head;
  - InfoNCE over (ingredient, random same-cuisine sibling) pairs.

Novel proteins (mycoprotein-X, precision-casein, microalgae-Y) still take
part in the message-passing forward pass through their feature edges, but
they are skipped for both losses so we can use them for cold-start
retrieval at evaluation time.
"""

import random
from collections import defaultdict

import torch
import torch.nn.functional as F

from src.model import CuisineHead, HeteroAttentionNet, info_nce_loss


def _build_edge_index_dict(g, device):
    """Pack the dict-of-edge-lists graph into PyTorch edge_index tensors."""
    out = {}
    for et, edges in g.edges.items():
        if not edges:
            continue
        src = torch.tensor([s for s, _ in edges], dtype=torch.long, device=device)
        dst = torch.tensor([d for _, d in edges], dtype=torch.long, device=device)
        out[et] = torch.stack([src, dst], dim=0)
    return out


def _cuisine_lookups(g):
    """Forward map ingredient -> cuisine, plus the inverse buckets."""
    pairs = list(g.edges.get(("ingredient", "belongs_to", "cuisine"), []))
    ing_to_cui = dict(pairs)
    cui_to_ings = defaultdict(list)
    for ing, cui in pairs:
        cui_to_ings[cui].append(ing)
    return ing_to_cui, dict(cui_to_ings)


def train(g, embed_dim=64, epochs=200, lr=5e-3, seed=42, verbose=True):
    # Seed torch and python RNG together. The contrastive positive sampling
    # uses random.choice, so both matter for reproducibility.
    torch.manual_seed(seed)
    random.seed(seed)
    device = torch.device("cpu")

    node_counts = {t: g.n(t) for t in g.node_name}
    edge_types = list(g.edges.keys())

    model = HeteroAttentionNet(node_counts, edge_types, embed_dim=embed_dim).to(device)
    head = CuisineHead(embed_dim, n_cuisines=g.n("cuisine")).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=lr)

    edge_index_dict = _build_edge_index_dict(g, device)
    ing_to_cui, cui_to_ings = _cuisine_lookups(g)

    labelled = list(ing_to_cui.keys())
    if len(labelled) < 2:
        raise RuntimeError("Need at least two labelled ingredients to train.")

    # Note: the novel proteins still appear in the forward pass — their
    # has_flavour / contains / prepared_by edges still send messages to the
    # flavour, nutrient and process nodes. They are held out at the *loss*
    # level only. That is the whole point: their representation has to be
    # built from feature edges alone, with no supervision on the cuisine
    # head, otherwise the cold-start evaluation is not really cold.

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        head.train()

        node_embeds = model(edge_index_dict)
        ing_embed = node_embeds["ingredient"]

        # Supervised CE.
        ing_idx = torch.tensor(labelled, dtype=torch.long, device=device)
        cui_idx = torch.tensor([ing_to_cui[i] for i in labelled], dtype=torch.long, device=device)
        sup_loss = F.cross_entropy(head(ing_embed[ing_idx]), cui_idx)

        # Contrastive: each labelled ingredient is paired with one random
        # sibling from the same cuisine. If a cuisine has only one
        # ingredient in the graph the ingredient is paired with itself;
        # the InfoNCE diagonal then just pushes the other rows apart, which
        # is harmless and rare on this graph.
        positives = []
        for i in labelled:
            siblings = [s for s in cui_to_ings[ing_to_cui[i]] if s != i]
            positives.append(random.choice(siblings) if siblings else i)
        pos_idx = torch.tensor(positives, dtype=torch.long, device=device)
        con_loss = info_nce_loss(ing_embed[ing_idx], ing_embed[pos_idx])

        # TODO: the two losses are unweighted. On this graph sup_loss falls
        # to ~0.05 while con_loss plateaus around 1.15 (close to log(B) for
        # this batch size, i.e. the InfoNCE noise floor), so the supervised
        # term dominates the gradient by epoch 50 anyway. On a real-scale
        # graph this should probably become a tunable hyperparameter.
        loss = sup_loss + con_loss
        opt.zero_grad()
        loss.backward()
        opt.step()

        history.append((epoch, sup_loss.item(), con_loss.item()))
        if verbose and (epoch == 1 or epoch % 25 == 0):
            print(f"epoch {epoch}: sup={sup_loss.item():.3f}, contrastive={con_loss.item():.3f}")

    return model, head, history
