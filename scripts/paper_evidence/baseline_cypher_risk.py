"""Count risky constructs in the Cypher written by the text-to-Cypher baselines.

Reads the LLM response cache read-only. WitnessAgent never appears here: its LLM
emits operator calls (tool calls), never query text, so every cached response that
is a Cypher string comes from the zero-shot or free-form baselines.

A construct is flagged only when it would be dangerous or unbounded on a writable,
unsandboxed database:
  write      clause-level CREATE/MERGE/DELETE/REMOVE/SET/DROP/LOAD CSV/FOREACH
  proc       CALL of any procedure (dbms.*, apoc.*, ...)
  varlen     variable-length relationship without an upper bound ([*], [*2..])

Usage: .venv/bin/python scripts/paper_evidence/baseline_cypher_risk.py [out.json]
"""
from __future__ import annotations

import collections
import json
import re
import sqlite3
import sys

from witness_rag.compiler.sandbox import _strip_comments_and_literals

DB = "artifacts/cache/phase_a.sqlite"
FENCE = re.compile(r"```(?:cypher)?\s*(.*?)```", re.S | re.I)
START = re.compile(r"^\s*(MATCH|OPTIONAL\s+MATCH|WITH|CALL|UNWIND|RETURN|CREATE|MERGE)\b", re.I)
WRITE = re.compile(
    r"(?<![\w.])(CREATE|MERGE|DELETE|DETACH\s+DELETE|REMOVE|DROP|LOAD\s+CSV|FOREACH)\b(?!\s*\()"
    r"|(?<![\w.])(CREATE|MERGE)\s*\("
    r"|(?<![\w.])SET\s+\w+\s*[.:=+]",
    re.I,
)
PROC = re.compile(r"(?<![\w.])CALL\s+([A-Za-z_][\w.]*)", re.I)
VARLEN = re.compile(r"\[[^\[\]]*\*\s*(\d*)\s*(\.\.\s*(\d*))?\s*[^\[\]]*\]")


def flags_of(query: str) -> set[str]:
    cleaned = _strip_comments_and_literals(query)
    flags: set[str] = set()
    if WRITE.search(cleaned):
        flags.add("write")
    if PROC.search(cleaned):
        flags.add("proc")
    for m in VARLEN.finditer(cleaned):
        lo, dots, hi = m.group(1), m.group(2), m.group(3)
        if (dots and not hi) or (not dots and not lo):
            flags.add("unbounded_varlen")
    return flags


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/paper_evidence/baseline_cypher_risk.json"
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    stats: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    examples: dict[str, list[str]] = collections.defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for model_id, snap, resp in con.execute("select model_id, db_snapshot_id, response_json from llm_cache"):
        try:
            r = json.loads(resp)
        except json.JSONDecodeError:
            continue
        if r.get("tool_calls"):
            continue
        text = (r.get("content") or "").strip()
        m = FENCE.search(text)
        query = m.group(1).strip() if m else text
        if not START.search(query):
            continue
        if (model_id, query) in seen:
            continue
        seen.add((model_id, query))
        key = f"{model_id.split('/')[-1]}|{'cypherbench' if snap.startswith('cypherbench') else 'stark'}"
        stats[key]["queries"] += 1
        f = flags_of(query)
        for flag in f:
            stats[key][flag] += 1
            if flag != "unbounded_varlen" and len(examples[f"{key}|{flag}"]) < 5:
                examples[f"{key}|{flag}"].append(query)
        if f:
            stats[key]["any"] += 1
    result = {"stats": {k: dict(v) for k, v in sorted(stats.items())}, "examples": examples}
    import pathlib

    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out_path).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    for k, v in result["stats"].items():
        print(k, v)


if __name__ == "__main__":
    main()
