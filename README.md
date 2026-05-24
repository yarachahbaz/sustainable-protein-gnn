# sustainable-protein-gnn

Small heterogeneous graph neural network for embedding food ingredients across flavour, nutrient, process and cuisine modalities. Includes a contrastive head for placing novel proteins (mycoprotein, precision-fermented casein, microalgae) into cuisine space when they have no recipe co-occurrence history to learn from.

Pure PyTorch. Runs on a CPU.

## Run it

```bash
git clone https://github.com/<your-username>/sustainable-protein-gnn.git
cd sustainable-protein-gnn
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_demo.py
```

Demo finishes in under 2 minutes on a laptop. Reproducible with `seed=42`.

Sample output:

```
[data] built heterogeneous graph: 5 node types, 4 edge types, 77 nodes, 227 edges
[train] epoch 001 | sup_loss=2.219 | contrastive_loss=7.918
[train] epoch 100 | sup_loss=0.171 | contrastive_loss=1.152
[train] epoch 200 | sup_loss=0.045 | contrastive_loss=1.147

[eval] leave-one-out top-3 cuisine recall: 0.920  (95% CI 0.800-1.000, n=25)

[eval] cold-start novel protein nearest neighbours:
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

## What it does

Five node types: `ingredient`, `flavour`, `nutrient`, `process`, `cuisine`.
Four edge types from ingredients out: `has_flavour`, `contains`, `prepared_by`, `belongs_to`.

The model is a one-layer heterogeneous attention network. Each edge type gets its own linear message function. For each destination node, messages from the same edge type are mean-aggregated. The per-edge-type aggregates are then pooled with a small attention vector. This is HAN with single-hop relations rather than full metapaths.

Training has two losses:
- supervised cuisine classification through a linear head (cross-entropy),
- InfoNCE contrastive loss over same-cuisine ingredient pairs.

Novel proteins (`mycoprotein-X`, `precision-casein`, `microalgae-Y`) are held out from both losses and only evaluated at retrieval time.

The demo graph is synthetic but plausible: 28 ingredients (3 held out), 20 flavour molecules, 10 nutrients, 10 processes, 9 cuisines. A real-world version would ingest FlavorDB / FooDB / USDA.

## Layout

```
sustainable-protein-gnn/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── run_demo.py
├── data/build_demo_graph.py
├── src/
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
└── scripts/inspect_graph.py
```

## References

- Wang et al., Heterogeneous Graph Attention Network, WWW 2019
- Dong et al., metapath2vec, KDD 2017
- Hu et al., Heterogeneous Graph Transformer, WWW 2020
- van den Oord et al., Representation Learning with Contrastive Predictive Coding, 2018

MIT licensed.
