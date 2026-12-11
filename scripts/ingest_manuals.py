"""CLI script to ingest equipment PDF manuals into partitioned ChromaDB collections."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.vectorstore import ingest_manuals


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    counts = ingest_manuals(reset=True)
    if not counts:
        print("No PDF manuals found to ingest.")
        sys.exit(1)
    for model, n in counts.items():
        print(f"Partition '{model}': ingested {n} chunks.")


if __name__ == "__main__":
    main()
