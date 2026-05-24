"""End-to-end demo: build the graph, train, evaluate.

Run from the repo root:

    python run_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.build_demo_graph import build_graph, summarise
from src.evaluate import cold_start_neighbours, leave_one_out_recall
from src.train import train


def main():
    g = build_graph()
    print("heterogeneous graph:", summarise(g))

    model, _, _ = train(g, embed_dim=64, epochs=200, lr=5e-3, seed=42, verbose=True)

    loo = leave_one_out_recall(model, g, k=3, n_bootstrap=500, seed=42)
    print(
        f"\nleave-one-out top-3 cuisine recall: {loo['recall']:.3f} "
        f"(95% CI {loo['ci95_low']:.3f}-{loo['ci95_high']:.3f}, n={loo['n']})"
    )

    print("\ncold-start nearest neighbours for novel proteins:")
    for novel, ns in cold_start_neighbours(model, g, top_k=3).items():
        print(f"  {novel}")
        for rank, info in enumerate(ns, start=1):
            print(
                f"    {rank}. {info['ingredient']:18s} "
                f"cuisine={info['cuisine']:14s}  sim={info['similarity']:.3f}"
            )


if __name__ == "__main__":
    main()
