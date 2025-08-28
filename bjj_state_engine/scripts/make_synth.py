from __future__ import annotations

from pathlib import Path

from bjj.datasets.synthetic import make_synthetic


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    nodes, edges = make_synthetic(root)
    print(f"wrote nodes: {nodes}")
    print(f"wrote edges: {edges}")


if __name__ == "__main__":
    main()
