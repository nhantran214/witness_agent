#!/usr/bin/env python3
"""Build the STaRK-protocol BM25 index and VSS document embeddings for STaRK-PRIME.

    python scripts/build_stark_protocol_index.py \
        --processed-dir data/raw/stark/<sha>/skb/prime/processed_x/processed \
        --out-dir artifacts/stark_prime/stark_protocol --commit-sha <sha>

See `witness_rag.baselines.stark_protocol` for what is reproduced from the STaRK code.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from witness_rag.baselines.stark_protocol import StarkPrimeDocuments, build_protocol_index
from witness_rag.infra.container_manager import load_profiles_config
from witness_rag.vector.faiss_mmap import Qwen3Embedder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--commit-sha", default="local")
    parser.add_argument("--profiles", type=Path, default=Path("configs/neo4j_profiles.yaml"))
    parser.add_argument("--embed-device", choices=("cpu", "cuda"), default="cuda")
    # ada-002 (the STaRK VSS embedder) accepts at most 8,191 tokens per document.
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)

    emb_cfg = load_profiles_config(args.profiles).embedding
    t0 = time.time()
    docs = StarkPrimeDocuments.from_processed_dir(args.processed_dir)
    print(f"loaded {len(docs.candidate_ids)} PRIME nodes in {time.time() - t0:.0f}s", flush=True)
    embedder = Qwen3Embedder(
        model_id=emb_cfg.default_model_id,
        device=args.embed_device,
        dim=emb_cfg.default_dim,
        max_seq_length=args.max_seq_length,
    )
    build_protocol_index(
        docs,
        args.out_dir,
        embedder=embedder,
        batch_size=args.batch_size,
        meta={"dataset_commit_sha": args.commit_sha, "max_seq_length": args.max_seq_length},
    )
    print(f"wrote {args.out_dir} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
