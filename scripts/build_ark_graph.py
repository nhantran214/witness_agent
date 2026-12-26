#!/usr/bin/env python3
"""Write the graph files behind the ARK port's tools (adjacency, names, snippets of PRIME)."""

from __future__ import annotations

import argparse
from pathlib import Path

from witness_rag.baselines.ark_agent import build_ark_graph
from witness_rag.baselines.stark_protocol import StarkPrimeDocuments

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    build_ark_graph(StarkPrimeDocuments.from_processed_dir(a.processed_dir), a.out_dir)
