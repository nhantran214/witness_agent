"""Build the results PDF of the submission version from the run folders (docs/submission_runs.md).

Every number of ours is computed here from outcomes.jsonl / traces.jsonl. A run that is not finished
shows "chưa xong" or "chờ", never a number from part of its questions. Rerun after each step.

Usage: PYTHONPATH=src python scripts/build_results_pdf.py [OUT.pdf]
"""

from __future__ import annotations

import html
import json
import sys
import tempfile
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

from witness_rag.eval.stats import exact_mcnemar_test, wilson_ci_95

RUNS, STEPS = Path("artifacts/runs"), Path("artifacts/submission/steps.txt")
OUT = Path("docs/Kết quả Witness Agent (bản nộp bài).pdf")
LLMS = {"q14": "Qwen3-14B", "q32": "Qwen3-32B", "l8": "Llama-3.1-8B", "g20": "gpt-oss-20b"}
FIRST = {"q14": "qwen3_14b_awq", "q32": "qwen3_32b_awq", "l8": "llama3_1_8b"}  # full runs of 06/12
METRIC = {"stark": "hit@1", "cb": "ex"}
SIZE = {"stark": 2801, "cb": 2348}
DATASET = {"stark": "stark_prime", "cb": "cypherbench"}
STARK_METRICS = ("hit@1", "hit@5", "recall@20", "mrr")
OURS, GRAY, GRAY_LIGHT = "#257de0", "#9a9a9a", "#cfcfcf"
Outcomes = dict[str, dict[str, Any]]


# ----------------------------------------------------------------------------- data
@cache
def load(run: str) -> dict[str, Outcomes]:
    by: dict[str, Outcomes] = {}
    path = RUNS / run / "outcomes.jsonl"
    if path.exists():
        for line in path.open():
            if line.strip():
                o = json.loads(line)
                by.setdefault(o["method"], {})[o["query_id"]] = o
    return by


@cache
def steps() -> dict[str, int]:
    rows = [x.split() for x in STEPS.read_text().splitlines() if x.strip() and x[0] != "#"]
    return {r[0]: int(r[3]) for r in rows}


def n_done(name: str) -> int:
    return sum(not o.get("error") for by in load(f"sub_{name}").values() for o in by.values())


def complete(name: str) -> bool:
    return name in steps() and n_done(name) >= steps()[name]


def state(name: str) -> str:
    """What to print where a number is missing."""
    n = n_done(name)
    return f'<span class="wait">{f"chưa xong {num(n)}/{num(steps()[name])}" if n else "chờ"}</span>'


def finished(name: str, method: str = "witness_agent") -> Outcomes | None:
    return load(f"sub_{name}").get(method) if complete(name) else None


def value(o: dict[str, Any], metric: str) -> float:
    return float((o.get("scores") or {}).get(metric, 0.0))


def mean(rows: Outcomes, metric: str) -> float:
    return 100 * sum(value(o, metric) for o in rows.values()) / len(rows)


def avg(rows: Outcomes, key: str) -> float:
    return sum(o[key] for o in rows.values()) / len(rows)


def current(bench: str) -> tuple[Outcomes, bool]:
    """The 14B run of the submission version, or round 11 (same settings) until it is finished."""
    rows = finished(f"main_{bench}_q14")
    if rows:
        return rows, True
    return load(f"full_{DATASET[bench]}_test_qwen3_14b_awq_r11")["witness_agent"], False


@cache
def levels(run: str) -> dict[str, str]:
    out = {}
    with (RUNS / run / "traces.jsonl").open() as lines:
        for line in lines:
            t = json.loads(line)
            out[t["request"]["query_id"]] = str(t["final_artifact"].get("evidence_level"))
    return out


# ----------------------------------------------------------------------------- text
def f(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def num(n: float) -> str:
    return f"{n:,.0f}".replace(",", ".")


def signed(x: float) -> str:
    return ("+" if x >= 0 else "") + f(x)


def p_text(p: float) -> str:
    return f(p, 3) if p >= 0.001 else f"{p:.0e}".replace("e-0", "e-").replace("-", "−")


def ci(rows: Outcomes, metric: str) -> str:
    _, lo, hi = wilson_ci_95(round(sum(value(o, metric) for o in rows.values())), len(rows))
    return f"{f(100 * lo, 1)}–{f(100 * hi, 1)}"


def compare(a: Outcomes, b: Outcomes, metric: str) -> list[str]:
    """a minus b on the questions both answered: difference, wins / losses, p, number of pairs."""
    both = sorted(a.keys() & b.keys())
    x, y = ([value(r[q], metric) > 0 for q in both] for r in (a, b))
    test = exact_mcnemar_test(x, y)
    return [signed(100 * (sum(x) - sum(y)) / len(both)), f"{test.a_only} / {test.b_only}",
            p_text(test.p_value), num(len(both))]


def esc(s: str) -> str:
    return html.escape(s)


def ref_hbar(items: list[tuple[str, float, str, str]], xmax: float, ticks: list[float]) -> str:
    """Single bars with a kind: 'ours', 'free' (published, training-free), 'trained'."""
    bar_h, gap, left, right, top, width = 11, 4, 300, 46, 6, 700
    plot_w = width - left - right
    fill = {"ours": OURS, "free": GRAY, "trained": GRAY_LIGHT}
    y = top
    parts = []
    for label, v, kind, note in items:
        w = plot_w * v / xmax
        weight = ' style="font-weight:600"' if kind == "ours" else ""
        parts.append(f'<text x="{left - 10}" y="{y + bar_h - 3}" text-anchor="end" class="ax-lab"'
                     f'{weight}>{esc(label)}<tspan class="note"> {esc(note)}</tspan></text>')
        parts.append(f'<path d="M{left},{y} h{w - 4} a4,4 0 0 1 4,4 v{bar_h - 8} a4,4 0 0 1 -4,4 '
                     f'h{-(w - 4)} z" fill="{fill[kind]}"/>')
        parts.append(f'<text x="{left + w + 5}" y="{y + bar_h - 3}" class="val">{f(v)}</text>')
        y += bar_h + gap
    grid = []
    for t in ticks:
        x = left + plot_w * t / xmax
        grid.append(f'<line x1="{x}" y1="{top - 2}" x2="{x}" y2="{y}" class="grid"/>'
                    f'<text x="{x}" y="{y + 14}" text-anchor="middle" class="tick">{f(t, 0)}</text>')
    return (f'<svg viewBox="0 0 {width} {y + 20}" class="chart" role="img">{"".join(grid)}'
            f'{"".join(parts)}</svg>')


def table(head: list[str], rows: list[list[str]], num_from: int = 1, cls: str = "",
          strong_rows: tuple[int, ...] = ()) -> str:
    th = "".join(f'<th class="{"n" if i >= num_from else ""}">{h}</th>' for i, h in enumerate(head))
    body = []
    for ri, r in enumerate(rows):
        tds = "".join(f'<td class="{"n" if i >= num_from else ""}">{c}</td>' for i, c in enumerate(r))
        body.append(f'<tr class="{"strong" if ri in strong_rows else ""}">{tds}</tr>')
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table>'


CSS = """
@page { size: A4; margin: 13mm 13mm 14mm 13mm; }
:root { --fg:#191919; --muted:#666; --line:#e4e4e4; --panel:#fafaf8; --accent:#257de0; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin:0; background:#fff; color:var(--fg); font-family:'Be Vietnam Pro','DejaVu Sans',sans-serif;
       font-size:9.2pt; line-height:1.5; }
h1 { font-family:'Noto Serif','DejaVu Serif',serif; font-weight:400; font-size:24pt; margin:2px 0 6px; }
h2 { font-size:12.5pt; font-weight:600; margin:22px 0 4px; break-after:avoid; }
h3 { font-size:10pt; font-weight:600; margin:14px 0 4px; break-after:avoid; }
p { margin:4px 0 6px; max-width:78ch; }
.eyebrow { font-size:7.6pt; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); }
.lede { font-size:10pt; max-width:84ch; }
.muted, .cap { color:var(--muted); }
.cap { font-size:8pt; margin:2px 0 6px; max-width:90ch; }
.tiles { display:grid; grid-template-columns:repeat(5,1fr); gap:8px; margin:14px 0 4px; }
.tile { border:1px solid var(--line); border-radius:8px; padding:9px 10px; background:var(--panel); }
.tile .l { font-size:7.2pt; color:var(--muted); line-height:1.35; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.tile .v { font-family:'Noto Serif','DejaVu Serif',serif; font-size:19pt; line-height:1.15; margin:3px 0 2px; }
.tile .s { font-size:7.2pt; color:var(--muted); line-height:1.35; }
.tile .s b { color:#0a7a2a; font-weight:600; }
table { width:100%; border-collapse:collapse; font-size:8.1pt; margin:4px 0 6px; break-inside:auto; }
th { text-align:left; font-weight:500; color:var(--muted); border-bottom:1px solid #cfcfcf; padding:4px 6px; }
td { border-bottom:1px solid var(--line); padding:3.5px 6px; vertical-align:top; }
td:first-child { white-space:nowrap; }
tr { break-inside:avoid; }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
tr.strong td { font-weight:600; }
.chart { width:100%; height:auto; display:block; margin:4px 0 2px; }
.chart .ax-lab { font-size:10.5px; fill:#191919; }
.chart .note { fill:#777; font-size:9.5px; }
.chart .val { font-size:9.5px; fill:#444; font-variant-numeric:tabular-nums; }
.chart .tick { font-size:9px; fill:#888; }
.chart .grid { stroke:#ececec; stroke-width:1; }
.legend { display:flex; flex-wrap:wrap; gap:14px; font-size:8pt; color:var(--muted); margin:6px 0 0; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:5px; vertical-align:-1px; }
.two { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
.box { border-left:3px solid var(--accent); background:var(--panel); padding:7px 11px; margin:8px 0; }
.box p { margin:3px 0; }
ul { margin:4px 0 6px; padding-left:18px; } li { margin:2px 0; max-width:92ch; }
code { font-family:'DejaVu Sans Mono',monospace; font-size:7.6pt; background:#f3f3f1; padding:0 3px; border-radius:3px; }
.section { break-inside:avoid; }
.pb { break-before:page; }
.foot p { max-width:none; margin:0; }
.foot { font-size:7.2pt; color:var(--muted); margin-top:10px; border-top:1px solid var(--line); padding-top:6px; }
.wait { color:#9a6a00; font-size:7.4pt; font-weight:400; }
"""

# ----------------------------------------------------------------------------- sections
def section(title: str, *parts: str) -> str:
    return f'<div class="section"><h2>{title}</h2>{parts[0]}</div>' + "".join(parts[1:])


def cap(text: str) -> str:
    return f'<p class="cap">{text}</p>'


def main_results() -> str:
    head = ["LLM", "STaRK hit@1", "CI 95%", "hit@5", "R@20", "MRR", "CypherBench EX", "CI 95%"]
    rows = []
    for key, name in LLMS.items():
        row = [name]
        for bench in ("stark", "cb"):
            metrics = STARK_METRICS if bench == "stark" else ("ex",)
            data, new = current(bench) if key == "q14" else (finished(f"main_{bench}_{key}"), True)
            if data is None:
                row += [state(f"main_{bench}_{key}")] + ["—"] * len(metrics)
                continue
            mark = "" if new else " †"
            row += [f"<b>{f(mean(data, metrics[0]))}</b>{mark}", ci(data, metrics[0])]
            row += [f(mean(data, m)) for m in metrics[1:]]
        rows.append(row)
    rows += [[name, '<span class="wait">chờ người dùng chạy (API)</span>'] + ["—"] * 6
             for name in ("GPT-4.1", "GPT-4o", "Gemini")]
    note = "" if all(current(b)[1] for b in SIZE) else (
        "† Số của lượt test vòng 11: cùng phương pháp và cùng mặc định, nhưng phát lại một phần cache LLM cũ và dùng "
        "luật bằng chứng trước khi siết. Lượt chạy lại từ cache rỗng sẽ thay các số này, dù cao hay thấp hơn. "
        "CypherBench vòng 11 có 2.347 câu; tính câu thiếu là sai thì EX 60,43.")
    return section("1. Kết quả chính trên tập test", cap(
        "Hệ đầy đủ, mỗi LLM một lượt trên toàn bộ STaRK-PRIME test (2.801 câu) và CypherBench test (2.348 câu, 7 đồ thị). "
        "Nhiệt độ 0, không suy nghĩ, không huấn luyện, mọi LLM dùng cùng một cấu hình.")
        + table(head, rows) + cap(note))


def baselines() -> str:
    names = {"bm25": "BM25", "vss": "VSS", "hybrid_rag": "Hybrid (RRF)", "ark_style_agent": "Agent kiểu ARK (tự viết lại)",
             "cypherbench_zeroshot": "Zero-shot", "freeform_cypher": "Cypher tự do"}
    parts = []
    for bench, title in (("stark", "STaRK-PRIME, hit@1"), ("cb", "CypherBench, EX")):
        rows = []
        for key, run in FIRST.items():
            ours = current(bench)[0] if key == "q14" else finished(f"main_{bench}_{key}")
            old = load(f"full_{DATASET[bench]}_test_{run}")
            # The retrievers use no LLM: one row each, with the first LLM.
            methods = [m for m in names if m in old and (key == "q14" or m not in ("bm25", "vss", "hybrid_rag"))]
            for i, m in enumerate(methods):
                pair = compare(ours, old[m], METRIC[bench]) if ours else [state(f"main_{bench}_{key}"), "—", "—", "—"]
                rows.append([LLMS[key] if i == 0 else "", names[m], f(mean(old[m], METRIC[bench])), *pair])
        parts.append(f"<h3>{title}</h3>" + table(
            ["LLM", "Baseline", "Baseline (%)", "Witness hơn", "Chỉ ta đúng / chỉ baseline đúng", "McNemar p", "Số cặp"],
            rows, num_from=2))
    return section("2. So với baseline trên cùng LLM", cap(
        "So cặp từng câu với kết quả ở mục 1. Mọi baseline lấy từ lượt test đầy đủ 06/12, không chạy lại. Agent kiểu ARK là bản tự viết "
        "lại (1 agent, tối đa 10 bước), không phải cấu hình của bài gốc; số bài gốc công bố ở mục 8. Hai baseline CypherBench chạy với giới "
        "hạn 15 giây mỗi truy vấn, bài gốc dùng 120 giây. gpt-oss-20b không có baseline. p chưa hiệu chỉnh so sánh nhiều lần.")
        + parts[0], parts[1])


LEVELS = {
    "PROVEN": "phát lại truy vấn từ bằng chứng ra đúng đáp án",
    "EMPTY": "truy vấn trả về rỗng",
    "COVERED": "mọi thực thể câu hỏi nêu đều có đường đi tới đáp án",
    "PARTIAL": "một phần điều kiện có bằng chứng",
    "TEXT_ONLY": "chỉ khớp văn bản", "NONE": "không có bằng chứng",
}


def evidence() -> str:
    names = [(b, k) for b in SIZE for k in LLMS if finished(f"main_{b}_{k}")]
    if names:
        cols = [(b, k, levels(f"sub_main_{b}_{k}"), finished(f"main_{b}_{k}") or {}) for b, k in names]
        rows = []
        for lv, what in LEVELS.items():
            row = [f"<b>{lv}</b>: {what}"]
            for b, _, level, data in cols:
                group = {q: o for q, o in data.items() if level.get(q) == lv}
                row.append(f"{f(100 * len(group) / len(data), 1)}% · {f(mean(group, METRIC[b]), 1)}" if group else "—")
            rows.append(row)
        body = table(["Mức", *(f"{'STaRK' if b == 'stark' else 'CypherBench'}<br>{LLMS[k]}" for b, k, _, _ in cols)], rows)
    else:
        body = table(["Mức", "Ý nghĩa", "Số liệu"],
                     [[f"<b>{k}</b>", v, state("main_stark_q14")] for k, v in LEVELS.items()], num_from=2)
    return section("3. Mức bằng chứng của đáp án (why-provenance)", cap(
        "Mỗi ô: tỉ lệ câu · độ chính xác (%) trong nhóm. Mức do luật xác định, không dùng đáp án đúng. Luật được siết ngày 25/12, "
        "trước các lượt chạy này; số liệu vòng 11 theo luật cũ nên không đưa vào đây.") + body)


def cost() -> str:
    rows = []
    for bench, title in (("stark", "STaRK"), ("cb", "CypherBench")):
        for key, llm in LLMS.items():
            data, new = current(bench) if key == "q14" else (finished(f"main_{bench}_{key}"), True)
            if data is None:
                rows.append([title, llm, state(f"main_{bench}_{key}"), "—", "—", "—"])
                continue
            wall = sorted(o["wall_ms"] / 1000 for o in data.values())
            # Only the 14B runs start from an empty cache with two workers, as the time is reported.
            seconds = f"{f(sum(wall) / len(wall), 1)} / {f(wall[len(wall) // 2], 1)}" if key == "q14" and new else "—"
            rows.append([title, llm + ("" if new else " †"), f(avg(data, "llm_turns"), 1), num(avg(data, "prompt_tokens")),
                         num(avg(data, "completion_tokens")), seconds])
    return section("4. Chi phí mỗi câu", cap(
        "Trung bình mỗi câu. Thời gian chỉ báo cho Qwen3-14B: 2 câu song song, cache rỗng, một GPU RTX 5880.")
        + table(["Benchmark", "LLM", "Lượt gọi LLM", "Token đầu vào", "Token sinh ra", "Giây (trung bình / trung vị)"], rows, num_from=2))


def per_graph() -> str:
    cols = {k: current("cb")[0] if k == "q14" else finished(f"main_cb_{k}") for k in LLMS}
    old = load("full_cypherbench_test_qwen3_14b_awq")
    where = {q: o["split"] for q, o in old["witness_agent"].items()}
    rows = []
    for g in sorted(set(where.values())):
        row = [g.removeprefix("cypherbench_").removesuffix("_test"), num(sum(s == g for s in where.values()))]
        for data in (*cols.values(), old["freeform_cypher"]):
            sub = {q: o for q, o in (data or {}).items() if where.get(q) == g}
            row.append(f(mean(sub, "ex"), 1) if sub else "—")
        rows.append(row)
    return section("5. CypherBench theo đồ thị (EX, %)", table(
        ["Đồ thị", "Số câu", *(f"Witness<br>{v}" for v in LLMS.values()), "Cypher tự do<br>Qwen3-14B"], rows))


ABLATIONS = {
    "stark": {"noex_stark_q14": "Bỏ ví dụ quỹ đạo", "abl_stark_no_tier2": "Bỏ bước LLM xếp hạng (Tier 2)",
              "abl_stark_view_node": "Tier 2 chỉ thấy nút", "abl_stark_view_trace": "Tier 2 thấy cả vết",
              "abl_stark_no_graph_evidence": "Bỏ bằng chứng đồ thị khi xếp hạng", "abl_stark_no_type_guard": "Bỏ kiểm tra kiểu đáp án",
              "abl_stark_no_gate": "Bỏ verifier", "abl_stark_no_intersect": "Bỏ PATTERN_INTERSECT",
              "abl_stark_no_anchor_completion": "Bỏ anchor completion"},
    "cb": {"abl_cb_no_gate": "Bỏ verifier", "abl_cb_no_ast_repair": "Bỏ sửa AST", "abl_cb_no_compile_first": "Bỏ compile-first",
           "abl_cb_no_shaping": "Bỏ định dạng đáp án", "abl_cb_no_lock": "Bỏ khoá chiều quan hệ"},
}


def ablations() -> str:
    parts = []
    for bench, title in (("stark", "STaRK, hit@1"), ("cb", "CypherBench, EX")):
        full = finished(f"main_{bench}_q14")
        rows = []
        for step, name in ABLATIONS[bench].items():
            data = finished(step)
            if data is None or full is None:
                rows.append([name, state(step), "—", "—", "—", "—", "—"])
                continue
            same = {q: o for q, o in full.items() if q in data}
            rows.append([name, f(mean(data, METRIC[bench])), f(mean(same, METRIC[bench])), *compare(data, same, METRIC[bench])])
        parts.append(f"<h3>{title}</h3>" + table(
            ["Biến thể", "Biến thể (%)", "Hệ đầy đủ (%)", "Chênh lệch", "Chỉ biến thể đúng / chỉ hệ đầy đủ đúng", "McNemar p", "Số cặp"], rows))
    return section("6. Ablation (Qwen3-14B)", cap(
        "Mỗi biến thể chỉ khác hệ đầy đủ ở đúng một thành phần. Chênh lệch âm nghĩa là thành phần đó có ích. Biến thể nào tốt hơn hệ "
        "đầy đủ vẫn báo nguyên như vậy; cấu hình không đổi theo kết quả này.") + parts[0], parts[1])


def clean() -> str:
    names = {"stark_prime_val_clean": "STaRK val chưa dùng", "stark_prime_human": "STaRK câu người viết",
             "cypherbench_art_clean": "CypherBench art", "cypherbench_soccer_clean": "CypherBench soccer"}
    rows = []
    for bench, splits in (("stark", list(names)[:2]), ("cb", list(names)[2:])):
        data = finished(f"clean_{bench}_q14")
        for split in splits:
            sub = {q: o for q, o in (data or {}).items() if o["split"] == split}
            label = "hit@1" if bench == "stark" else "EX"
            rows.append([names[split], label, *([num(len(sub)), f(mean(sub, METRIC[bench])), ci(sub, METRIC[bench])] if sub
                                                else ["—", state(f"clean_{bench}_q14"), "—"])])
    return section("7. Tập câu hỏi chưa từng dùng (Qwen3-14B)", cap(
        "Câu chưa lượt chạy nào trước 25/12 từng dùng: STaRK 141 câu val và 98 câu người viết; CypherBench 700 câu art và 278 câu soccer. "
        "Hai đồ thị art và soccer đã dùng khi phát triển, chỉ câu hỏi là mới. Đồ thị biology (7,5 triệu quan hệ) không chạy được: bộ nạp cần hơn 43 GB RAM.")
        + table(["Tập", "Chỉ số", "Số câu", "Witness (%)", "CI 95%"], rows, num_from=2))


def published() -> str:
    def ours(bench: str) -> list[tuple[str, float, str, str]]:
        out = []
        for key, llm in LLMS.items():
            data, new = current(bench) if key == "q14" else (finished(f"main_{bench}_{key}"), True)
            if data:
                out.append((f"Witness + {llm}", mean(data, METRIC[bench]), "ours", "" if new else "vòng 11"))
        return out

    stark = [*ours("stark"), ("GRASP", 77.3, "trained", "Qwen3-1.7B, SFT+RL"), ("GraphRAFT", 63.7, "trained", "SFT"),
             ("ARK", 48.20, "free", "GPT-4.1"), ("AF-Retriever", 46.2, "free", "GPT-OSS-120B"),
             ("ResonatE", 43.09, "trained", "không LLM"), ("mFAR", 40.0, "trained", ""), ("MoR", 36.41, "trained", "Llama-3.2-3B"),
             ("ARK (distilled)", 31.87, "trained", "Qwen3-8B"), ("KAR", 30.35, "free", "GPT-4o"),
             ("HybGRAG", 28.56, "free", "Claude 3 Sonnet"), ("GPT-4 reranker", 18.28, "free", "test-0.1"), ("BM25", 12.75, "free", "")]
    cb = [*ours("cb"), ("claude-sonnet-4.6 + CypherGuard", 94.68, "trained", ""), ("gpt-5.4-mini + CypherGuard", 88.50, "trained", ""),
          ("claude-sonnet-4.6 zero-shot", 71.76, "free", ""), ("gpt-5.4-mini zero-shot", 63.42, "free", ""),
          ("claude3.5-sonnet zero-shot", 61.58, "free", ""), ("gpt-4o zero-shot", 60.18, "free", ""),
          ("qwen2.5-72b zero-shot", 41.87, "free", ""), ("gemini1.5-pro zero-shot", 39.95, "free", ""),
          ("llama3.1-70b zero-shot", 38.84, "free", ""), ("gpt-4o-mini zero-shot", 31.43, "free", ""),
          ("llama3.1-8b zero-shot", 18.82, "free", "")]
    return section("8. Đối chiếu với số liệu đã công bố", cap(
        "Các số công bố dùng LLM khác nên chỉ để định vị, không phải phép so cùng điều kiện. Xanh: báo cáo này; xám đậm: không huấn "
        "luyện; xám nhạt: có huấn luyện hoặc có bước sửa truy vấn riêng.") + "<h3>STaRK-PRIME test, hit@1 (%)</h3>"
        + ref_hbar(sorted(stark, key=lambda r: -r[1]), 80, [0, 20, 40, 60, 80]),
        f'<div class="section"><h3>CypherBench test, EX (%)</h3>{ref_hbar(sorted(cb, key=lambda r: -r[1]), 100, [0, 20, 40, 60, 80, 100])}</div>')


def progress() -> str:
    rows = [[f"<code>{n}</code>", f"{num(min(n_done(n), want))} / {num(want)}",
             "xong" if complete(n) else ("chưa xong" if n_done(n) else "chờ")] for n, want in steps().items()]
    half = (len(rows) + 1) // 2
    head = ["Lượt chạy", "Số câu", "Trạng thái"]
    return section("9. Tình trạng các lượt chạy", cap(
        "Theo thứ tự chạy. Quy tắc đặt ra trước khi chạy: "
        "<code>docs/submission_runs.md</code>.") + f'<div class="two">{table(head, rows[:half])}{table(head, rows[half:])}</div>')


def tiles() -> str:
    out = []
    for bench, name in (("stark", "STaRK test · hit@1"), ("cb", "CypherBench test · EX")):
        data, new = current(bench)
        before = load(f"full_{DATASET[bench]}_test_qwen3_14b_awq")["witness_agent"]
        out.append((f"{name}<br>Qwen3-14B{'' if new else ' · vòng 11 †'}", f(mean(data, METRIC[bench]), 1),
                    f"<b>{signed(mean(data, METRIC[bench]) - mean(before, METRIC[bench]))}</b> so với bản 06/12"))
    ready = sum(complete(n) for n in steps())
    out.append(("Lượt chạy cho bài báo<br>LLM chạy tại chỗ", f"{ready}/{len(steps())}", "đã xong; số còn thiếu ghi là chờ"))
    return '<div class="tiles" style="grid-template-columns:repeat(3,1fr)">' + "".join(
        f'<div class="tile"><div class="l">{a}</div><div class="v">{b}</div><div class="s">{c}</div></div>' for a, b, c in out) + "</div>"


def page() -> str:
    now = datetime.now().strftime("%d/%m/%Y %H:%M")
    return f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>Kết quả Witness Agent, bản nộp bài</title>
<link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600&family=Noto+Serif:wght@400&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<div class="eyebrow">Bản đóng băng 25/12/2026 cho bài Knowledge-Based Systems · cập nhật {now}</div>
<h1>Kết quả Witness Agent, bản nộp bài</h1>
<p class="lede">Kết quả của phiên bản dùng để nộp bài: mã và cấu hình đóng băng ngày 25/12, các lượt chạy với LLM tại chỗ.
Các dòng LLM qua API (GPT-4.1, GPT-4o, Gemini) để trống, chờ người dùng chạy. Lượt nào chưa chạy hết thì không báo số.</p>
{tiles()}
<div class="box"><p><b>Phiên bản này gồm:</b> bằng chứng đồ thị khi xếp hạng (vòng 11), sửa AST bản 5, ba ví dụ quỹ đạo từ STaRK train,
và chứng cứ kiểm tra được cho từng đáp án. <b>Mới so với vòng 11:</b> luật mức bằng chứng chặt hơn, không đổi đáp án.
Chỉ Witness Agent được chạy lại; số của các phương pháp khác lấy từ lượt 06/12 hoặc từ bài gốc.</p></div>
{main_results()}{baselines()}{evidence()}{cost()}{per_graph()}{ablations()}{clean()}{published()}{progress()}
</body></html>"""


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        src = Path(tmp) / "report.html"
        src.write_text(page())
        browser = p.chromium.launch()
        tab = browser.new_page()
        tab.goto(f"file://{src}", wait_until="networkidle")
        tab.evaluate("document.fonts.ready")
        tab.pdf(path=str(out), format="A4", print_background=True, prefer_css_page_size=True, display_header_footer=True,
                header_template="<span></span>", footer_template='<div style="font-size:7px;color:#999;width:100%;text-align:center">'
                'Kết quả Witness Agent, bản nộp bài · <span class="pageNumber"></span>/<span class="totalPages"></span></div>')
        browser.close()
    print(out)


if __name__ == "__main__":
    main()
