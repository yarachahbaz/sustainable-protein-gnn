# sustainable-protein-gnn

A small heterogeneous graph neural network that embeds food ingredients
across flavour, nutrient, process and cuisine modalities. The contrastive
head is there for the case I actually care about: placing novel proteins
(mycoprotein, precision-fermented casein, microalgae) into cuisine space
when they have no recipe history to learn from.

Plain PyTorch, CPU only. The point of the repo is the architecture and the
cold-start evaluation, not the dataset — the demo graph is synthetic.

## Running it

```bash
git clone https://github.com/yarachahbaz/sustainable-protein-gnn.git
cd sustainable-protein-gnn
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_demo.py
```

About two minutes on a laptop. Reproducible with `seed=42`.

Expected output:

```
heterogeneous graph: 5 node types, 4 edge types, 77 nodes, 227 edges
epoch 1: sup=2.219, contrastive=7.918
epoch 25: sup=1.447, contrastive=1.220
epoch 50: sup=0.676, contrastive=1.173
epoch 75: sup=0.312, contrastive=1.159
epoch 100: sup=0.171, contrastive=1.152
epoch 125: sup=0.109, contrastive=1.150
epoch 150: sup=0.077, contrastive=1.149
epoch 175: sup=0.057, contrastive=1.148
epoch 200: sup=0.045, contrastive=1.147

leave-one-out top-3 cuisine recall: 0.920 (95% CI 0.800-1.000, n=25)

cold-start nearest neighbours for novel proteins:
  mycoprotein-X
    1. tofu               cuisine=japanese        sim=0.210
    2. miso               cuisine=japanese        sim=0.205
    3. salmon             cuisine=japanese        sim=0.200
  precision-casein
    1. halloumi           cuisine=middle_eastern  sim=0.123
    2. chickpea           cuisine=middle_eastern  sim=0.121
    3. feta               cuisine=middle_eastern  sim=0.120
  microalgae-Y
    1. ghee               cuisine=indian          sim=0.234
    2. lentil             cuisine=indian          sim=0.229
    3. yogurt             cuisine=indian          sim=0.228
```

## What's in it

Five node types: `ingredient`, `flavour`, `nutrient`, `process`, `cuisine`.
Four forward edge types from ingredients: `has_flavour`, `contains`,
`prepared_by`, `belongs_to`. Reverse edges are added inside the model so
that flavour / nutrient / process / cuisine nodes also receive messages.

The model is a single layer of HAN-style message passing. Each edge type
has its own linear message function. For every destination node, messages
from the same edge type are mean-aggregated; the per-edge-type aggregates
are then pooled with a small attention vector. Single-hop rather than
metapaths, mostly because the demo graph is too small for metapaths to add
anything.

Training has two losses, summed without weighting:
- cross-entropy from ingredient embedding to cuisine label, via a single
  linear head;
- InfoNCE over (ingredient, random same-cuisine sibling) pairs.

The novel proteins (`mycoprotein-X`, `precision-casein`, `microalgae-Y`)
carry only their feature-modality edges. They participate in the forward
pass because their `has_flavour` / `contains` / `prepared_by` edges still
send messages to the flavour, nutrient and process nodes, but they are
held out from both losses. They get evaluated at retrieval time only.

## Caveats

This is a synthetic demo, not a benchmark.

- The graph has 25 labelled ingredients across 9 cuisines. Top-3 recall of
  0.92 should not be over-interpreted — the bootstrap CI (0.80-1.00)
  reflects how few held-out points there are.
- The InfoNCE loss plateaus near the noise floor of the batch and stops
  contributing once the supervised head has converged. The two losses are
  unweighted, which is fine here but probably wrong at scale.
- The cold-start retrievals for the three novel proteins look reasonable
  given the flavour / nutrient / process profiles I gave them, but those
  profiles are themselves invented. Nothing here is validated against a
  real food-science source.
- Cuisine labels are my own judgement calls (see the note at the top of
  `data/build_demo_graph.py`).

A realistic version would replace `data/build_demo_graph.py` with an
ingestion of FlavorDB / FooDB / USDA, scale up to thousands of
ingredients, re-weight the two losses, and probably move to two layers of
message passing so flavour and process can interact through nutrient (and
vice versa) instead of only through ingredients.

## Layout

```
sustainable-protein-gnn/
├── README.md
├── requirements.txt
├── LICENSE
├── run_demo.py             # build graph, train, evaluate
├── data/build_demo_graph.py
└── src/
    ├── model.py            # HeteroAttentionNet + CuisineHead + InfoNCE
    ├── train.py            # training loop
    └── evaluate.py         # LOO recall + cold-start retrieval
```

MIT licensed.
