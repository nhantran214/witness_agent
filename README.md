# witness-lpg-rag

Witness agent truy xuất trên đồ thị tri thức dạng labeled property graph (Neo4j). README này hướng dẫn:

1. chuẩn bị môi trường;
2. chạy đánh giá đầy đủ trên STaRK và CypherBench;
3. đọc bảng thống kê;
4. chọn LLM để so với số liệu đã công bố.

## 1. Chuẩn bị

| Thành phần | Ghi chú |
|---|---|
| `.venv/` | Môi trường Python của dự án: `pip install -e .` cộng thêm các gói dev. |
| `.venv-vllm/` | vLLM, cài tách riêng để không xung đột torch. Chỉ cần khi chạy model local. |
| Docker | Image Neo4j `witness-lpg-neo4j:2026.10.2-community` (xem `docker/`). |
| GPU | Đã kiểm tra trên RTX 5070 Ti 16 GB với `Qwen/Qwen3-14B-AWQ`. |
| `.env` | Chép từ `.env.example`. Bí mật chỉ nằm ở đây, file đã được gitignore. |

Trong `.env`, điền `NEO4J_AUTH` (dạng `user/password`) và `VLLM_API_KEY` (chuỗi ngẫu nhiên). Các key API như `OPENAI_API_KEY` và `OPENROUTER_API_KEY` để trống cho tới khi có. `run_all.sh` sẽ từ chối chạy model API nếu key còn trống.

Không bao giờ truyền mật khẩu qua dòng lệnh. Các script tự nạp `.env`; khi gọi Python trực tiếp, dùng `set -a; . ./.env; set +a`.

### Dữ liệu và đồ thị

Dữ liệu được ghim theo commit Hugging Face (xem `configs/neo4j_profiles.yaml`):

- STaRK `snap-stanford/stark@88269e2`
- CypherBench `megagonlabs/cypherbench@fd80c26`

Mỗi đồ thị được nạp một lần thành volume Neo4j chỉ đọc, kèm chỉ mục vector:

```bash
set -a; . ./.env; set +a
SHA=fd80c26a9f5447e4c9ba952cc70575544117306c
R=data/raw/cypherbench/$SHA
for g in company fictional_character flight_accident geography movie nba politics; do
  .venv/bin/python scripts/ingest_graph.py --graph cypherbench_$g \
    --input-dir $R/graphs/simplekg/${g}_simplekg.json \
    --schema-json $R/graphs/schemas/${g}_schema.json \
    --qa-path $R/test.json --artifacts-dir artifacts/cypherbench_$g --commit-sha $SHA
done
```

Trước khi niêm phong (seal) volume, cổng parity chạy lại mọi truy vấn gold và chỉ in số đếm, không in nội dung câu hỏi test. `nba` có 1/270 câu mà truy vấn gold chạy lại cho kết quả khác đáp án phát hành, nên được nạp với `--max-parity-failures 1`. Mọi phương pháp đều được chấm theo đáp án phát hành (`answer_json`).

STaRK-PRIME (`artifacts/stark_prime`) đã được nạp sẵn.

## 2. Chạy đánh giá đầy đủ

```bash
./run_all.sh --benchmark stark       --model qwen3_14b_awq   # STaRK-PRIME test
./run_all.sh --benchmark cypherbench --model qwen3_14b_awq   # CypherBench test, 7 đồ thị
./run_all.sh --benchmark all         --model qwen3_14b_awq   # cả hai, lần lượt
```

| Tùy chọn | Ý nghĩa |
|---|---|
| `--model <profile>` | Một profile trong `configs/models.yaml`. Model local thì vLLM tự bật và tắt; model API cần key trong `.env`. |
| `--workers N` | Số câu chạy song song cho mỗi phương pháp. Mặc định là 2, khớp `--max-num-seqs 2` của vLLM. |
| `--limit N` | Chỉ lấy N câu mỗi split, dùng để smoke test. |
| `--methods m1 m2` | Chỉ chạy một số phương pháp. |
| `--fresh` | Xóa kết quả cũ của thư mục chạy. Mặc định là chạy tiếp. |
| `--run-tag TAG` | Hậu tố tên thư mục chạy. Mặc định là tên profile. |

Mọi lượt chạy đều **chạy tiếp được**. Gọi lại đúng lệnh cũ thì các câu đã xong được bỏ qua, còn câu bị lỗi (vLLM hoặc Neo4j sập) được chạy lại. Lượt chạy tự dừng sau 8 câu lỗi liên tiếp, để không ghi hàng nghìn điểm 0.

Kết quả của mỗi lượt nằm trong `artifacts/runs/full_<benchmark>_<tag>/`:

| File | Nội dung |
|---|---|
| `outcomes.jsonl` | Một dòng mỗi (câu, phương pháp): điểm, trạng thái, token, thời gian. |
| `traces.jsonl` | Toàn bộ quỹ đạo của witness agent. |
| `summary.json` | Chỉ số và kiểm định so cặp. |
| `run_meta.json` | Model, config, commit. |
| `run.log`, `vllm.log` | Log. |

Muốn chạy với một config tự viết, gọi trực tiếp:

```bash
.venv/bin/python scripts/run_phase_a.py --config <yaml> --start-vllm \
  [--allow-test-eval] [--resume] [--model-profile P] [--run-dir D] [--workers N] \
  [--splits S ..] [--methods M ..] [--limit-per-split N]
```

### Phương pháp được so sánh (cùng backbone LLM)

| Benchmark | Phương pháp | Mô tả |
|---|---|---|
| STaRK | `witness_agent` | Phương pháp của dự án. |
| | `bm25` | BM25 (Lucene) trên tên và văn bản của nút. Baseline BM25 của paper STaRK. |
| | `vss` | Truy xuất dense bằng Qwen3-Embedding-0.6B, thay cho ada-002 trong baseline VSS. |
| | `hybrid_rag` | BM25 + dense, gộp bằng RRF. |
| | `vss_llm_reranker` | LLM reranker của paper STaRK: VSS top-20, mỗi ứng viên được LLM chấm điểm theo prompt gốc. Chạy trên tập con chính thức test-0.1 (280 câu), đúng giao thức của paper. |
| | `ark_style_agent` | Cài lại ARK (agent khám phá KG theo chiều rộng và chiều sâu). |
| | `freeform_cypher` | Text-to-Cypher tự sửa lỗi. |
| CypherBench | `witness_agent` | Phương pháp của dự án. |
| | `cypherbench_zeroshot` | Baseline chính thức của CypherBench: đúng prompt, chuỗi schema và một lần gọi như `zero_shot_nl2cypher.py`. EX so sánh trực tiếp được với Table 3 của paper. |
| | `freeform_cypher` | Zero-shot cộng vòng tự sửa lỗi khi truy vấn báo lỗi. |

Những điểm khác với code gốc, cần ghi trong paper:

- VSS dùng Qwen3-Embedding thay cho ada-002.
- Tài liệu đưa vào reranker gồm văn bản tối đa 1.500 ký tự và tối đa 10 hàng xóm cho mỗi quan hệ.
- CypherBench chạy qua sandbox chỉ đọc, timeout 15 giây; paper dùng 120 giây.

### Thời gian ước tính với Qwen3-14B-AWQ trên 16 GB, 2 worker

Ước tính dựa trên các lượt chạy val 300 câu:

- **STaRK-PRIME test, 2.801 câu:**
  - witness khoảng 8–10 giờ;
  - ark khoảng 5 giờ;
  - freeform khoảng 1 giờ;
  - reranker trên 280 câu khoảng 40 phút;
  - BM25, VSS, hybrid mỗi phương pháp dưới 15 phút.
- **CypherBench test, 2.348 câu:** khoảng 6–10 giờ.

## 3. Bảng thống kê

```bash
.venv/bin/python scripts/collect_results.py            # mọi lượt trong artifacts/runs
.venv/bin/python scripts/collect_results.py --runs 'artifacts/runs/full_*'
```

Script ghi ra `results/RESULTS.md` và `results/results.csv`. `run_all.sh` tự gọi script này sau mỗi benchmark; gọi tay lúc đang chạy cũng được, khi đó script báo kết quả tạm thời.

Mỗi lượt × split × phương pháp có các cột:

- n;
- hit@1 hoặc EX, kèm CI 95% Wilson;
- hit@5, R@20;
- MRR, kèm CI 95% bootstrap;
- so cặp với `witness_agent` trên các câu chung: McNemar exact (`+a/-b` là số câu chỉ witness đúng / chỉ baseline đúng), randomization test trên MRR;
- số câu lỗi, prompt token mỗi câu, giây mỗi câu.

Hai dòng gộp:

- **CypherBench `ALL (micro)`:** EX trên toàn bộ 2.348 câu, như Table 3 của paper.
- **STaRK `@ test-0.1`:** mọi phương pháp trên tập con 280 câu, để so với reranker và các số đã công bố trên tập 10%.

## 4. Chọn LLM để so với số liệu đã công bố

Muốn so trực tiếp với một con số đã công bố, phải dùng cùng backbone với paper đó. Mỗi model chạy là một lệnh `run_all.sh --model <profile>`.

| Profile | Mục đích | Số liệu công bố để đối chiếu | Key |
|---|---|---|---|
| `qwen3_14b_awq` (local) | Mọi so sánh cùng backbone ở trên. Không có số công bố cùng model. | — | không cần |
| `gpt-4.1` | STaRK: so trực tiếp với ARK, backbone chính của ARK. | ARK PRIME hit@1 48.20 / R@20 69.46 / MRR 57.68 | `OPENAI_API_KEY` |
| `gpt-4o` | STaRK: ARK-GPT-4o, KAR, 4StepFocus | ARK-GPT-4o PRIME 36.01 / 60.13 / 46.44; KAR PRIME 30.35 / 50.81 / 39.22 | `OPENAI_API_KEY` |
| `gpt-4o-2024-08-06` | CypherBench, đúng snapshot của paper | EX 60.18 | `OPENAI_API_KEY` |
| `gpt-4o-mini` | CypherBench, model rẻ | EX 31.43 | `OPENAI_API_KEY` |
| `qwen2.5-72b` (OpenRouter) | CypherBench, open-weight | EX 41.87 | `OPENROUTER_API_KEY` |
| `gpt-oss-120b` (OpenRouter) | STaRK: AF-Retriever, kết quả open-weight mạnh nhất | AF-Retriever PRIME hit@1 46.2 / MRR 54.0 | `OPENROUTER_API_KEY` |

Đề xuất thứ tự chạy:

1. **Qwen3-14B local:** cả hai benchmark, cho bảng so sánh cùng backbone.
2. **`gpt-4.1` trên STaRK:** chạy thử khoảng 100 câu val trước. Đây là phép so trực tiếp quan trọng nhất cho STaRK.
3. **`gpt-4o-2024-08-06` trên CypherBench:** `cypherbench_zeroshot` cần tái tạo được khoảng 60 EX; sau đó so witness trên cùng model.
4. **Nếu muốn có kết quả open-weight:** `qwen2.5-72b` (CypherBench) và `gpt-oss-120b` (STaRK).

Lưu ý:

- Các profile API đã khai báo nhưng chưa chạy thử.
- Hai profile OpenRouter phụ thuộc vào việc nhà cung cấp hỗ trợ `tools` và `response_format`.
- Claude 3.5 Sonnet (CypherBench EX 61.58) và Claude 3 Opus/Sonnet (AvaTaR, HybGRAG) đã bị Anthropic ngừng phục vụ, nên không tái tạo được đúng backbone.

### Số liệu đã công bố (tham khảo)

**STaRK, tập test đầy đủ trừ khi ghi chú.** Bốn cột là hit@1 / hit@5 / R@20 / MRR, đơn vị %:

| Phương pháp | Backbone | Huấn luyện? | PRIME | Nguồn |
|---|---|---|---|---|
| BM25 | — | không | 12.75 / 27.92 / 31.25 / 19.84 | STaRK, arXiv 2404.13207 |
| ada-002 (VSS) | — | không | 12.63 / 31.49 / 36.00 / 21.41 | STaRK |
| multi-ada-002 | — | không | 15.10 / 33.56 / 38.05 / 23.49 | STaRK |
| GPT-4 reranker (test-0.1) | GPT-4 | không | 18.28 / 37.28 / 34.05 / 26.55 | STaRK |
| KAR | GPT-4o | không | 30.35 / 49.30 / 50.81 / 39.22 | arXiv 2410.13765 |
| HybGRAG | Claude 3 Sonnet | không | 28.56 / 41.38 / 43.58 / 34.49 | arXiv 2412.16311 |
| MoR | Llama-3.2-3B | có | 36.41 / 60.01 / 63.48 / 46.92 | arXiv 2502.20317 |
| mFAR | — | có | 40.0 / 65.9 / 72.6 / 52.0 | arXiv 2410.20056 |
| AF-Retriever | GPT-OSS-120B | không | 46.2 / 63.7 / – / 54.0 | arXiv 2505.09246 |
| ARK | GPT-4.1 | không | 48.20 / 69.57 / 69.46 / 57.68 | arXiv 2601.13969 |
| ARK (distilled) | Qwen3-8B | có | 31.87 / 51.10 / 57.22 / 41.08 | arXiv 2601.13969 |

**CypherBench, test, zero-shot** (arXiv 2412.18702, Table 3). Chỉ số là EX:

| Model | EX |
|---|---|
| claude3.5-sonnet | 61.58 |
| gpt-4o (2024-08-06) | 60.18 |
| qwen2.5-72b | 41.87 |
| gemini1.5-pro | 39.95 |
| llama3.1-70b | 38.84 |
| gpt-4o-mini | 31.43 |
| llama3.1-8b | 18.82 |

CypherGuard (arXiv 2610.41755), cùng tập 2.348 câu:

| Model | Zero-shot EX | Có CypherGuard |
|---|---|---|
| gpt-5.4-mini | 63.42 | 88.50 |
| claude-sonnet-4.6 | 71.76 | 94.68 |

## 5. Quy tắc dữ liệu

- Split test (STaRK `test` và `test-0.1`, 7 đồ thị test của CypherBench) chỉ chạy khi có `--allow-test-eval`. `run_all.sh` bật cờ này vì nó dành cho lượt đo cuối cùng.
- **Không tinh chỉnh dựa trên lỗi ở tập test.**
- Phát triển chỉ dùng val/dev. `configs/query_sets/stark_prime_val_tuned.txt` liệt kê các câu val đã dùng để tinh chỉnh; `configs/experiments/phase_a_stark_fresh300.yaml` là tập val giữ riêng, cũng không được dùng để tinh chỉnh.
- Cache LLM (`artifacts/cache/phase_a.sqlite`) phát lại các prompt giống hệt, nên chạy lại cho cùng quỹ đạo.

## 6. Kiểm thử

```bash
.venv/bin/python -m pytest tests -q
ruff check src tests
.venv/bin/python -m mypy src
```
