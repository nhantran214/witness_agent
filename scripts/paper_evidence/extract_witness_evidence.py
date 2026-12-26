"""Offline evidence from existing WitnessAgent traces (no LLM, no database).

For each run: per-query rows (status, correctness, witness size, explored size,
certificates, audit, sandbox/schema feedback, verifier rejections, top-1 clause
coverage) written to <out>/<run>.jsonl, plus step_summary.json.

Usage:
  python scripts/paper_evidence/extract_witness_evidence.py artifacts/paper_evidence/rows \
      full_cypherbench_test_qwen3_14b_awq full_stark_prime_test_qwen3_14b_awq ...
"""
import json, sys, collections, statistics
from pathlib import Path
from multiprocessing import Pool

RUNS = Path('/home/ai/ethan/witness_agent/artifacts/runs')
OUT = Path(sys.argv[1])
RUN_NAMES = sys.argv[2:]

SANDBOX_PREFIX = ('STATIC_', 'EXPLAIN_', 'RUNTIME_')
SCHEMA_CODES = {'UNKNOWN_NODE_PROPERTY', 'UNKNOWN_REL_TYPE', 'UNKNOWN_LABEL', 'UNKNOWN_REL_PROPERTY',
                'INVALID_PROPERTY_NAME', 'INVALID_IDENTIFIER'}


def correct(scores):
    if 'ex' in scores:
        return scores['ex']
    return scores.get('hit@1')


def one(run):
    outcomes = {}
    with open(RUNS / run / 'outcomes.jsonl') as f:
        for l in f:
            d = json.loads(l)
            if d['method'] == 'witness_agent':
                outcomes[d['query_id']] = d
    rows = []
    err_counter = collections.Counter()
    n_steps = 0
    repair_mentions = 0
    with open(RUNS / run / 'traces.jsonl') as f:
        for l in f:
            d = json.loads(l)
            qid = d['request']['query_id']
            o = outcomes.get(qid)
            if o is None:
                continue
            fa = d.get('final_artifact') or {}
            audit = fa.get('minimality_audit') or {}
            cp = fa.get('clause_proofs') or {}
            agg = cp.get('aggregate_results') or {}
            ws = fa.get('witness_subgraph') or {}
            rc = fa.get('ranked_candidates') or []
            top = rc[0] if rc else None
            if top is not None and top.get('witness_slice'):
                w_nodes = len(top['witness_slice'].get('nodes') or [])
                w_edges = len(top['witness_slice'].get('edges') or [])
            else:
                w_nodes = len(ws.get('nodes') or [])
                w_edges = len(ws.get('edges') or [])
            mask = (top or {}).get('clause_satisfaction_mask') or {}
            pb = d.get('phase1_regime_b') or {}
            pa = d.get('phase1_regime_a') or {}
            steps = d.get('steps') or []
            codes = [s.get('error_code') for s in steps if s.get('error_code')]
            n_steps += len(steps)
            err_counter.update(codes)
            repair_mentions += sum(1 for s in steps if 'repair' in (s.get('observation_summary') or '').lower())
            explored = len(d['provenance_dag'].get('touched_element_ids') or []) if d.get('provenance_dag') else None
            rows.append({
                'qid': qid,
                'split': o['split'],
                'status': o['status'],
                'correct': correct(o['scores']),
                'mrr': o['scores'].get('mrr'),
                'regime': d.get('regime'),
                'w_nodes': w_nodes,
                'w_edges': w_edges,
                'audit_trace_nodes': audit.get('trace_nodes'),
                'audit_witness_nodes': audit.get('witness_nodes'),
                'audit_passed': audit.get('passed'),
                'audit_checked': {k: (v or {}).get('checked_count', 0) for k, v in (audit.get('by_clause_class') or {}).items()},
                'touched_elements': explored,
                'pool_nodes': len(pb.get('pool_nodes') or []) if pb else None,
                'pool_edges': len(pb.get('pool_edges') or []) if pb else None,
                'n_absence': len(cp.get('absence_certificates') or []),
                'n_optimality': len(agg.get('optimality_certificates') or []),
                'n_group': len(agg.get('group_witnesses') or []),
                'has_aggregate': bool(agg),
                'top_cov': (sum(bool(v) for v in mask.values()) / len(mask)) if mask else None,
                'top_tier1': (top or {}).get('tier1_score'),
                'n_clauses': len(((d.get('final_plan') or {}).get('clauses')) or []),
                'n_steps': len(steps),
                'codes': codes,
                'verifier_rejections': d.get('verifier_rejections', 0),
                'spot_check': d.get('spot_check_triggered'),
                'psjs_fallback': fa.get('psjs_fallback_mode'),
            })
    with open(OUT / f'{run}.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    return run, {'n': len(rows), 'n_steps': n_steps, 'errors': dict(err_counter.most_common()),
                 'repair_mentions': repair_mentions}


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(min(4, len(RUN_NAMES))) as p:
        res = dict(p.map(one, RUN_NAMES))
    (OUT / 'step_summary.json').write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, v['n'], v['n_steps'], 'repair_mentions', v['repair_mentions'])
        print('   ', list(v['errors'].items())[:12])
