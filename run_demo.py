"""End-to-end demo: build the graph, train, evaluate.

Run from the repo root:

    python run_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from data.build_demo_graph import build_graph, summarise
from src.evaluate import cold_start_neighbours, leave_one_out_recall
from src.train import train


def main():
    g = build_graph()
    print("[data] built heterogeneous graph:", summarise(g))

    model, _head, _hist = train(g, embed_dim=64, epochs=200, lr=5e-3, seed=42, verbose=True)

    loo = leave_one_out_recall(model, g, k=3, n_bootstrap=500, seed=42)
    print(
        "\n[eval] leave-one-out top-3 cuisine recall: "
        f"{loo['recall']:.3f}  (95% CI {loo['ci95_low']:.3f}-{loo['ci95_high']:.3f}, n={loo['n']})"
    )

    nbrs = cold_start_neighbours(model, g, top_k=3)
    print("\n[eval] cold-start novel protein nearest neighbours:")
    for novel, ns in nbrs.items():
        print(f"  {novel}")
        for rank, info in enumerate(ns, start=1):
            print(
                f"    {rank}. {info['ingredient']:18s} "
                f"cuisine={info['cuisine']:14s}  sim={info['similarity']:.3f}"
            )


if __name__ == "__main__":
    main()
