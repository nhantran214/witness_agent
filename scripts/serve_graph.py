#!/usr/bin/env python3
"""CLI for serving a sealed Neo4j volume in hardened read-only mode (R3, KTD1, KTD7)."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

from witness_rag.infra.container_manager import (
    Neo4jContainerManager,
    compute_serve_ram_gib,
    load_profiles_config,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve a sealed Neo4j volume in read-only mode with RAM guard and write canary."
    )
    parser.add_argument("--graph", required=True, help="Graph profile name")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to sealed manifest.json")
    parser.add_argument(
        "--profiles",
        type=Path,
        default=Path("configs/neo4j_profiles.yaml"),
        help="Path to neo4j_profiles.yaml",
    )
    parser.add_argument(
        "--compose-file",
        type=Path,
        default=Path("docker/docker-compose.neo4j.yaml"),
        help="Path to docker-compose.neo4j.yaml",
    )
    parser.add_argument(
        "--allow-test-eval",
        action="store_true",
        help="Explicit opt-in required to serve any held-out test graph (KTD7).",
    )
    parser.add_argument(
        "--detach",
        action="store_true",
        help="Verify canary + warmup and exit leaving read-only container running.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profiles_cfg = load_profiles_config(args.profiles)
    profile = profiles_cfg.get_profile(args.graph)
    ram_gib = compute_serve_ram_gib(profile, profiles_cfg.host_budget)

    mgr = Neo4jContainerManager(
        compose_file=args.compose_file,
        profiles_config=profiles_cfg,
    )
    driver, manifest = mgr.start_serve_mode(
        args.graph,
        args.manifest,
        allow_test_eval=args.allow_test_eval,
    )
    print(
        json.dumps(
            {
                "status": "SERVING_READ_ONLY",
                "graph": args.graph,
                "bolt_uri": mgr.bolt_uri,
                "db_snapshot_id": manifest.db_snapshot_id,
                "schema_hash": manifest.schema_hash,
                "ram_budget_gib": round(ram_gib, 2),
                "ram_ceiling_gib": round(profiles_cfg.host_budget.max_budget_gib, 2),
                "write_canary": "REJECTED_OK",
            },
            indent=2,
        )
    )

    if args.detach:
        driver.close()
        return 0

    stop_requested = False

    def _handle_sig(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        while not stop_requested:
            time.sleep(0.5)
    finally:
        driver.close()
        mgr.stop_active_container(timeout_s=60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
