"""Print graph stats and a few sample edges. Sanity check."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.build_demo_graph import NODE_TYPES, build_graph, summarise


def main():
    g = build_graph()
    print("[summary]", summarise(g))
    print()
    for t in NODE_TYPES:
        print(f"node type {t!r}: n={g.n(t)}")
        for name in g.node_name[t][:5]:
            print(f"  - {name}")
        if g.n(t) > 5:
            print(f"  ... ({g.n(t) - 5} more)")
        print()
    for et, edges in g.edges.items():
        print(f"edge type {et}: m={len(edges)}, first 3 edges:")
        for s, d in edges[:3]:
            src = g.node_name[et[0]][s]
            dst = g.node_name[et[2]][d]
            print(f"  {src} --{et[1]}--> {dst}")
        print()
    print(f"novel proteins (no cuisine label): {g.novel_ingredients}")


if __name__ == "__main__":
    main()
