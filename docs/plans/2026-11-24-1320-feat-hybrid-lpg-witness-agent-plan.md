---
title: Hybrid LPG Operator Algebra and Minimal Why-Provenance Witness Agent - Plan
type: feat
date: 2026-11-24
artifact_contract: ce-unified-plan/v1
product_contract_source: ce-plan-bootstrap
execution: code
---

# Hybrid LPG Operator Algebra and Minimal Why-Provenance Witness Agent - Plan

**Target repo:** `witness-lpg-rag` (kho mã nguồn Python độc lập đặt cạnh workspace kho bài báo khảo sát; mọi đường dẫn tệp trong kế hoạch này đều là repo-relative theo `witness-lpg-rag`).

---

## Goal Capsule

- **Objective:** Nhà nghiên cứu và phản biện tạp chí Q1 có thể chạy tái lập một hệ thống truy xuất thông tin cho GraphRAG trên Neo4j Labeled Property Graph đạt độ chính xác truy xuất nút và truy vấn chính xác vượt các baseline training-free SOTA 2025–2026 (`ARK`, `HybGRAG`, `CypherGuard`-style / freeform Cypher) trên `STaRK` và `CypherBench`, đồng thời trả về đồ thị con chứng nhân tối thiểu được kiểm chứng tự động vừa **trực tiếp nâng độ chính xác xếp hạng (`WitnessRank`)** vừa giảm đáng kể chi phí token ngữ cảnh ở tầng sinh câu trả lời.
- **Means:** Xây dựng AI Agent training-free vận hành trên đại số 11 toán tử CISC lai LPG nhận biết hồ sơ lưu trữ (`SchemaProfiler` $\rho(r)$ + chỉ mục lai đa trường `identity`/`context` + `Soft-Hard PATTERN_INTERSECT`) kết hợp bộ đóng chứng nhân why-provenance hai chế độ tất định (`WitnessClose`), tái xếp hạng điều kiện hóa trên chứng nhân tối thiểu (`WitnessRank`) và tự kiểm chứng ngữ nghĩa `Clause-to-AST` + `1-Row Witness Spot-Check` trên `Neo4j 2026.10.2-community` (KTD1–KTD7).
- **Authority hierarchy:** Product Contract `R<N>` thắng về hành vi sản phẩm; Planning Contract `KTD<N>` thắng về cơ chế kỹ thuật trong biên `R<N>`; Implementation Units `U<N>` chỉ nêu phần cục bộ; Acceptance Examples và Key Flows minh họa chứ không sửa đổi `R<N>`.
- **Execution profile:** Triển khai mã nguồn Python 3.13 trên workstation Ubuntu (30 GiB RAM, 185 GiB đĩa trống, RTX 5070 Ti 16 GiB VRAM, Docker 29.1.3), ưu tiên test-first trên micro-fixture đồ thị tổng hợp trước khi chạy sweep benchmark đầy đủ.
- **Stop conditions:** Dừng và báo blocker nếu cổng kiểm chứng tương đương truy vấn vàng trên `CypherBench` dưới 100% ở đồ thị dev hoặc thất bại parity mù trên 7 volume test, nếu cổng khả thi sớm 100 câu (`n=1`) chạy ngay sau `U6` trên RTX 5070 Ti cho tỷ lệ parse tool-call dưới 98% hoặc OOM KV cache, hoặc nếu bộ kiểm định tối thiểu theo lớp mệnh đề của `WitnessClose` không đạt 100% trên micro-fixture.
- **Ship owner:** Tác giả chính phối hợp `ce-work` hoàn thiện từng unit từ `U1` đến `U8` và chạy cổng kiểm chứng trước khi tổng hợp bảng số liệu bài báo.

---

## Product Contract

### Summary

Hệ thống xây dựng một engine truy xuất thông tin GraphRAG dựa trên AI Agent chạy trực tiếp trên các node của Neo4j Labeled Property Graph theo Hướng A, độc lập với tầng sinh câu trả lời. Agent lập kế hoạch bằng một đại số 11 toán tử CISC gọn nhận biết thống kê lưu trữ cạnh (`SchemaProfiler` đo hệ số đối xứng $\rho(r)$ và fan-out để chặn lỗi đếm gấp đôi và ngược chiều), kết hợp gieo hạt lai đa trường (`identity` vs `context` BM25+vector), mở rộng và giao mẫu mềm–cứng đa neo đẩy xuống máy chủ Neo4j, xử lý phủ định và tổng hợp phi đơn điệu, kiểm chứng chéo ngữ nghĩa trên chứng nhân mẫu (`Clause-to-AST` + `1-Row Witness Spot-Check`), rồi đóng chứng nhân tối thiểu (`WitnessClose`) và tái xếp hạng ứng viên trực tiếp trên tập chứng nhân tối thiểu $W^*(a)$ (`WitnessRank`). Toàn bộ hệ thống đi kèm 3 mệnh đề/định lý lý thuyết chuẩn Q1, bộ khung nạp dữ liệu, kiểm chứng tính tối thiểu theo từng lớp mệnh đề, replay ngoại tuyến không tốn LLM, và đánh giá thống kê trên `STaRK` và `CypherBench`.

### Problem Frame

Các phương pháp GraphRAG và agent trên đồ thị giai đoạn 2024–2026 bộc lộ ba điểm nghẽn căn bản khi áp dụng lên Neo4j Labeled Property Graph. Thứ nhất, agent đi bộ 1-hop (`Think-on-Graph`, `TeGRA`, `ARK` ACL 2026) không có giao tập đa neo phía máy chủ và gộp phẳng trường văn bản, nên mất recall nặng tại hub node mật độ cao (`STaRK-PRIME` bậc TB 125.2 khiến `ARK` tụt xuống 48.2% Hit@1) và phải tốn tới 20 bước duyệt. Thứ hai, các hệ thống Text-to-Cypher hiện đại (`CypherGuard` 10/2026, `CypherSmith` ACL 2026) dù đạt thực thi cao vẫn bất lực trước nhóm lỗi *"executing-yet-wrong-rows"* (truy vấn chạy không lỗi, trả về kết quả không rỗng nhưng đếm gấp đôi trên cạnh đối xứng, rơi rớt ràng buộc, hoặc sai ngữ nghĩa quan hệ ở đồ thị đa cạnh như `fictional_character` và `politics`). Thứ ba, các hệ thống hiện nay tách rời hoàn toàn truy xuất với chứng nhân tối thiểu: nhồi toàn bộ vết khám phá vào prompt làm loãng ngữ cảnh rerank/sinh câu trả lời, trong khi chưa tận dụng đồ thị con chứng nhân tối thiểu $W^*(a)$ vừa để đảm bảo tính đầy đủ bằng chứng (provenance sufficiency) vừa trực tiếp nâng chất lượng xếp hạng `Hit@1`/`MRR`.

### Key Decisions

- **Chọn Hướng A (Đại số toán tử lai LPG kết hợp bao đóng chứng nhân why-provenance tối thiểu)** (session-settled: user-directed — chosen over Direction B epistemic graph repair and Direction C path-policy governance: Hướng A giải quyết đồng thời khoảng trống tận dụng cấu trúc LPG và khoảng cách truy xuất–sinh bằng chứng nhân tối thiểu trên các benchmark sẵn có `STaRK` và `CypherBench`). Governs R1, R2, R4, R7, R11.
- **Khóa cặp benchmark lõi v1 là `STaRK` và `CypherBench`, hoãn `GraphRAG-Bench` sang v2** (session-settled: user-approved — chosen over running all three benchmarks in v1: tập trung ra kết quả Q1 lõi đo cả truy xuất nút lai lẫn `PSJS` trước khi mở rộng tầng đánh giá tài liệu đầu-cuối). Governs R11, R12.
- **Vận hành training-free trên cả API thương mại lẫn mô hình open-weight cục bộ** (session-settled: user-approved — chosen over RL or trajectory distillation in v1: chứng minh giá trị độc lập của đại số toán tử và chứng nhân mà không phụ thuộc tinh chỉnh trọng số hay mô hình đóng). Governs R9, R13.
- **Tách độc lập tầng truy xuất xuất `WitnessArtifact` khỏi tầng sinh câu trả lời** (session-settled: user-approved — chosen over a coupled retrieve-and-generate loop: cô lập đóng góp truy xuất và cho phép chạy ablation chứng nhân ngoại tuyến không tốn chi phí LLM). Governs R7, R10.
- **Tạo kho mã nguồn độc lập và nạp trực tiếp đồ thị từ benchmark** (session-settled: user-approved — chosen over embedding code inside the literature corpus workspace or building a raw-text KG extractor: giữ sạch ranh giới kỹ thuật và loại bỏ nhiễu chất lượng trích xuất đồ thị khỏi phép đo truy xuất). Governs R14.

### Requirements

**Data Ingestion and Graph Lifecycle**

- R1. Hệ thống nạp toàn bộ 3 đồ thị bán cấu trúc của `STaRK` (`amazon`, `mag`, `prime`) và 7 đồ thị kiểm thử cộng 1 đồ thị dev (`terrorist_attack`) của `CypherBench` vào các volume `Neo4j` riêng biệt, bảo toàn đầy đủ nhãn, thuộc tính có kiểu (`STR`, `INT`, `FLOAT`, `DATE`, `LIST[STR]`), thuộc tính cạnh và siêu dữ liệu hướng cạnh mà không phụ thuộc gói `stark-qa`.
- R2. Mọi node trong hệ thống mang định danh miền bất biến (`node_idx` cho `STaRK`, `eid` cho `CypherBench`) song song với `elementId` của Neo4j và cờ `is_candidate` cho `STaRK`, kèm `manifest.json` khóa `db_snapshot_id` cùng hồ sơ lưu trữ đồ thị `schema_profile` (chữ ký kiểu cạnh có hướng, hệ số đối xứng $\rho(r)$, thống kê fan-out và top-3 giá trị mẫu enum) nhằm chống lệch bộ nhớ đệm và loại bỏ lỗi hướng/đếm gấp đôi khi dựng lại đồ thị.
- R3. Mọi truy vấn trực tuyến của agent chỉ chạy trên container Neo4j ở chế độ chỉ đọc cấp engine và được kiểm chứng bằng phép thử từ chối ghi lúc khởi động trước khi tiếp nhận truy vấn.

**Hybrid LPG Operator Algebra and Agent Control**

- R4. Agent điều khiển truy xuất thông qua một tập gọn 11 toán tử CISC có kiểu rõ ràng vận hành trên handle bộ nhớ làm việc bất biến (`PoolHandle`, `ScalarOrTableHandle`) và tham chiếu thực thể đã ghim (`EntityRef`), bao gồm: truy vấn lược đồ (`SCHEMA_INSPECT`), lấy mẫu giá trị thuộc tính (`SAMPLE_VALUES`), gieo hạt lai đa trường `identity`/`context` BM25+vector (`ANCHOR_SEARCH`), mở rộng nhận biết độ đối xứng $\rho(r)$ có lọc thuộc tính (`TYPED_EXPAND`), giao mẫu mềm–cứng đa neo phía máy chủ trước cắt top-k trả kèm bitmask phủ mệnh đề (`PATTERN_INTERSECT`), phép toán tập hợp (`SET_COMBINE`), kiểm tra vắng mặt `NOT EXISTS` (`CHECK_ABSENCE`), tổng hợp/sắp xếp phi đơn điệu (`AGGREGATE_PROJECT`), đọc tiến triển văn bản node (`INSPECT_NODES`), chấm điểm ngữ nghĩa trên tập ứng viên (`SCORE_SEMANTIC`), và gửi chứng nhân (`SUBMIT_WITNESS`); tuyệt đối không cấp công cụ thực thi Cypher thô tự do trong vòng lặp Hướng A và hỗ trợ cấu hình danh sách toán tử bật/tắt (`enabled_operators`) cho ablation.
- R5. Trước khi thực thi trên Neo4j, mọi câu lệnh Cypher biên dịch từ toán tử phải đi qua lớp kiểm soát 4 tầng chặn lệnh ghi, đường dẫn độ dài không chặn trên, `AllNodesScan`, `CartesianProduct` ngoài ngoại lệ tra cứu đơn thực thể, và cưỡng chế giới hạn thời gian, bộ nhớ giao dịch, số bước, số node chạm tới và ngân sách token.
- R6. Mọi kết quả quan sát trả về cho agent phải tuân theo tiết lộ tiến triển có giới hạn token, loại bỏ mảng vector embedding, bọc văn bản lấy từ đồ thị trong thẻ ngăn cách dữ liệu không tin cậy, và luôn phát cờ cắt ngắn (`truncated`), bậc thực tế tại hub (`observed_degree`) cùng chẩn đoán khi giao tập rỗng.

**Two-Regime Witness Closure and Output Contract**

- R7. Đầu ra chuẩn của tầng truy xuất là một `WitnessArtifact` có kiểu chứa đồ thị con chứng nhân tối thiểu (`witness_subgraph`), bằng chứng từng mệnh đề (`clause_proofs` gồm dẫn xuất dương, chứng chỉ vắng mặt cho `NOT EXISTS`, và kết quả bảng/vô hướng tất định cho tổng hợp), danh sách ứng viên xếp hạng bằng `WitnessRank` kèm lát chứng nhân tối thiểu cho từng ứng viên (`ranked_candidates`), trạng thái kết thúc phân loại rõ (`VERIFIED_COMPLETE`, `EMPTY_VERIFIED`, `PARTIAL_BUDGET_EXHAUSTED`, `TIMEOUT_FALLBACK`, `EMPTY_FAILED`, `LLM_PARSE_FAILURE`), và `trace_id`.
- R8. Chế độ đầu ra của phiên truy vấn (`output_mode`: `RANKED_ENTITIES` hoặc `EXACT_TABLE`) là tham số hợp đồng đầu vào của caller (`QueryRequest`), không để LLM tự đoán lúc `SUBMIT_WITNESS` và không rẽ nhánh theo tên benchmark. Việc chọn chế độ đóng chứng nhân (Regime A: biên dịch Cypher chuẩn PSJS nhận biết $\rho(r)$, kiểm tra phủ `Clause-to-AST` + `1-Row Witness Spot-Check` có điều kiện chống lỗi không-rỗng-nhưng-sai, kèm truy vết why-provenance tinh gọn và mở rộng phi đơn điệu; Regime B: phủ mệnh đề + cắt tỉa leave-one-out tất định + chiếu thuộc tính tinh gọn + `WitnessRank` điều kiện hóa trên tập $W^*(a_i)$) được quyết định thuần túy từ `output_mode` kết hợp cấu trúc `ClausePlan` (`HARD` hay `SOFT`).
- R9. Vòng lặp agent hỗ trợ đồng nhất cả endpoint chuẩn OpenAI thương mại lẫn mô hình open-weight chạy cục bộ trên GPU 16 GiB VRAM và hỗ trợ bầu chọn đa quỹ đạo ($n \in \{1, 2, 3\}$) mà vẫn bảo toàn tính tối thiểu nghiêm ngặt của chứng nhân đầu ra.
- R10. Mọi lượt truy xuất ghi lại `RetrievalTrace` tự chứa toàn bộ `ProvenanceDAG`, ràng buộc pha 1 từ Neo4j, verdict Tầng 2 `WitnessRank` (nếu bật trực tuyến) và các thông số bộ nhớ đệm, bảo đảm pha 2 của `WitnessClose`, Tầng 1 tất định `WitnessRank` và các ablation chứng nhân chạy lại hoàn toàn ngoại tuyến (0 lệnh gọi LLM, 0 lệnh gọi Neo4j) cho kết quả giống hệt từng bit.

**Benchmark Evaluation and Q1 Reproducibility**

- R11. Hệ thống đánh giá tái lập trọn bộ thước đo chính thức của `STaRK` (`Hit@1`, `Hit@3`, `Hit@5`, `Recall@20`, `MRR`) và `CypherBench` (`EX`, `PSJS` chính thức trên `elementId` node), đồng thời tính `Fine-Grained Witness F1/Jaccard` (nút + cạnh + thuộc tính chiếu) trên phân mảnh Core-GQL đơn điệu của `CypherBench` thông qua bộ trích xuất chứng nhân vàng bằng parser AST OpenCypher từ `gold_cypher` (tiền tính và lưu vào tệp tham chiếu `gold_references.jsonl` gắn `db_snapshot_id` để phục vụ replay 0-Neo4j; các câu phi đơn điệu chấm bằng `EX`, `PSJS`, tỷ lệ nén và kiểm định tối thiểu theo lớp), báo cáo đầy đủ tỷ lệ nén vết-sang-chứng nhân và tỷ lệ đạt kiểm định tối thiểu tự động 100%.
- R12. Bộ khung thực nghiệm tách bạch hoàn toàn chế độ cache tái lập (`read_write`/`read_only`) khỏi lát đo độ trễ lạnh (`record_only`), hạch toán riêng `prompt_tokens`, `completion_tokens`, `thinking_tokens`, `embedding_tokens` và độ trễ LLM/DB/WitnessClose, đồng thời thực hiện kiểm định ý nghĩa thống kê cấp truy vấn (McNemar và paired randomization hiệu chỉnh Holm–Bonferroni).
- R13. Bộ khung thực nghiệm bảo đảm công bằng ngân sách suy luận thời gian kiểm thử ($n \in \{1, 3\}$, cùng quyền đọc lược đồ và giới hạn bước/token) cho mọi đối chứng Q1, bao gồm: (a) các baseline cô lập cùng chỉ mục (`Hybrid RAG`, `Free-Form Text-to-Cypher` có sandbox và bầu chọn tự nhất quán $n=3$, `ARK`-style 2-tool agent khớp ngân sách bước + $n=3$, cùng ablation tắt từng toán tử `enabled_operators`, ablation bộ đóng chứng nhân `Full Trace`/`PCST`/`Coarse` và **ablation tái xếp hạng 4 đầu vào**: `No Rerank` vs `Node-Only Rerank` vs `Full-Trace Rerank` vs `Minimal-Witness Rerank` (`WitnessRank`)), (b) ít nhất một runner baseline chính thức chưa chỉnh sửa cho mỗi benchmark (`STaRK` và `CypherBench`, chạy cách ly môi trường riêng để không xung đột Python 3.13), và (c) lát đối chứng embedding chuẩn trên `STaRK-PRIME` (so sánh `Qwen3-Embedding-0.6B` với embedding chuẩn bài báo `text-embedding-ada-002`/`text-embedding-3-large`) nhằm loại trừ nhiễu do mô hình vector.
- R14. Mọi thông tin xác thực (API key, mật khẩu Neo4j) chỉ đọc từ biến môi trường và bị chặn tuyệt đối khỏi mọi `RetrievalTrace`, cache và tệp kết quả xuất bản.
- R15. Hệ thống kiểm chứng trực tiếp giá trị đầu-cuối của đồ thị con chứng nhân tối thiểu ở tầng sinh câu trả lời bằng một đầu đọc đóng băng (`AnswerGenerator` tách khỏi vòng lặp truy xuất) trên lát phân tầng (stratified slice) của `STaRK` và `CypherBench`, đo độ chính xác khôi phục đáp án so với ground truth (`answer_ids` / kết quả `EX`) và mức giảm token ngữ cảnh đầu vào giữa `WitnessArtifact` tối thiểu so với `Full Trace`, `PCST` và `Coarse Witness`.

### Success Criteria

- Độ chính xác nạp dữ liệu đạt 100% tương đương kết quả thực thi (`EX`) trên tập truy vấn vàng của `CypherBench` đồ thị dev (`terrorist_attack`) so với loader chuẩn của Megagon, vượt cổng parity mù trên cả 7 volume test trước khi niêm phong, và đạt 100% kiểm tra tồn tại `answer_ids` trên `STaRK`.
- Tỷ lệ kiểm định tự động tính tối thiểu nghiêm ngặt theo đúng bất biến của từng lớp mệnh đề (đơn điệu dương, chứng chỉ phi đơn điệu và mệnh đề `SOFT` Regime B) đạt 100% trên toàn bộ bộ micro-fixture toán học và trên các truy vấn hoàn tất của tập benchmark, có báo cáo tách riêng theo lớp.
- Tỷ lệ nén ngữ cảnh vết-sang-chứng nhân ($1 - |W^*|/|G_{\text{trace}}|$) dương rõ rệt, và thử nghiệm đầu đọc đóng băng (`AnswerGenerator`, R15) trên lát phân tầng chứng minh mức giảm token ngữ cảnh đầu vào đáng kể mà không làm suy giảm độ chính xác khôi phục đáp án so với `Full Agent Trace`.
- Trên lát khả thi sớm 100 câu (`n=1`, 50 `STaRK-PRIME` + 50 `CypherBench` dev) ngay sau `U6`, mô hình open-weight cục bộ 16 GiB VRAM đạt tỷ lệ parse tool-call có cấu trúc trên 98% mà không OOM KV cache/RAM; trên tập kiểm thử chính thức với ngân sách suy luận khớp nhau ($n \in \{1, 3\}$), hệ thống hoàn chỉnh vượt các baseline `ARK`-style, `Free-Form Text-to-Cypher` và runner chính thức của benchmark có ý nghĩa thống kê ($p < 0.05$ sau hiệu chỉnh Holm–Bonferroni).

### Key Flows

- F1. Benchmark Ingestion and Volume Sealing
  - **Trigger:** Nhà nghiên cứu chạy CLI nạp một đồ thị của `STaRK` hoặc `CypherBench` theo commit SHA đã ghim trên HuggingFace.
  - **Steps:** Tải dữ liệu thô; chuẩn hóa định danh bất biến, kiểu dữ liệu và nhãn `SNAKE_CASE`; xuất CSV chuẩn RFC-4180; chạy `neo4j-admin database import full` vào volume riêng; khởi động Neo4j chế độ ghi để tạo ràng buộc, chỉ mục toàn văn đa trường (`identity`/`context`), chỉ mục vector `float16` đa trường bên ngoài và chạy `SchemaProfiler` đo hệ số đối xứng $\rho(r)$, hồ sơ fan-out cùng top-3 giá trị mẫu enum; chạy cổng parity truy vấn vàng và ghi `manifest.json`; dừng container êm.
  - **Outcome:** Volume Neo4j sẵn sàng gắn chỉ đọc kèm `db_snapshot_id`, `schema_profile` và `manifest.json` đã kiểm chứng.
  - **Covered by:** R1, R2, R3.
- F2. Verifier-Gated Online Retrieval and Two-Regime Witness Closure
  - **Trigger:** Engine nhận một `QueryRequest` gồm truy vấn ngôn ngữ tự nhiên $q$, hợp đồng đầu ra `output_mode` (`RANKED_ENTITIES` | `EXACT_TABLE`) và cấu hình ngân sách (`max_steps=10`) trên đồ thị đang phục vụ chỉ đọc.
  - **Steps:** Nạp `SchemaSummary` (kèm bảng hướng cạnh, hệ số đối xứng $\rho(r)$ và top-3 giá trị mẫu enum để không đốt bước thăm dò) vào system prompt tĩnh hỗ trợ prefix cache; agent lập `ClausePlan` có thể chỉnh sửa (qua trường tùy chọn `plan_revision` đính kèm lượt gọi toán tử, không tốn lượt phụ và cấm hạ cấp mệnh đề `HARD` xuống `SOFT`); lặp gọi 11 toán tử CISC qua biên dịch tham số hóa nhận biết $\rho(r)$ và sandbox 4 tầng, cập nhật `WorkingMemory` và `ProvenanceDAG`; khi agent gọi `SUBMIT_WITNESS`, bộ kiểm chứng tất định rà soát mọi mệnh đề `HARD`, kiểm tra phủ `Clause-to-AST` và kích hoạt `1-Row Witness Spot-Check` có điều kiện cho Regime A khi gặp vùng rủi ro không-rỗng-nhưng-sai (từ chối và yêu cầu sửa tối đa 2 lần trong ngân sách bước); khi đạt hoặc hết ngân sách, chạy `WitnessClose` theo Regime A hoặc Regime B (kèm `WitnessRank` tái xếp hạng ứng viên trên tập chứng nhân tối thiểu $W^*(a_i)$) và lưu `RetrievalTrace`.
  - **Outcome:** Phát ra `WitnessArtifact` hợp lệ và `RetrievalTrace` tự chứa có thể replay ngoại tuyến.
  - **Covered by:** R4, R5, R6, R7, R8, R10.
- F3. Multi-Trajectory Voting and Offline Ablation Replay
  - **Trigger:** Bộ khung thực nghiệm chạy sweep với $n \in \{1, 2, 3\}$ quỹ đạo hoặc chạy replay ablation từ các `RetrievalTrace` đã lưu.
  - **Steps:** Với $n=3$, cấp seed và `trajectory_idx` riêng vào khóa cache, giới hạn song song theo ngân sách KV GPU, lọc bỏ quỹ đạo lỗi trước khi bầu chọn (W-RRF + chọn chứng nhân tối thiểu phủ mệnh đề cao nhất ở Regime B; gom cụm tương đương `EX` bất biến hoán vị cột ở Regime A); ở chế độ replay, chạy lại pha 2 của `WitnessClose` với các biến thể `Full Trace` / `PCST` / `Coarse` / `Fine-Grained` mà không gọi LLM hay Neo4j rồi tính kiểm định thống kê.
  - **Outcome:** Tập chỉ số per-query không thiếu mẫu, báo cáo thống kê và bảng ablation tái lập hoàn toàn.
  - **Covered by:** R9, R10, R11, R12, R13.

### Acceptance Examples

- AE1. Multi-Anchor Hub Intersection Without Truncation Loss
  - **Covers:** R4, R5, R6.
  - **Given:** Đồ thị micro-fixture có một hub node nối 50.000 cạnh trong đó chỉ 2 nút đích đồng thời thỏa mãn ràng buộc neo A và neo B.
  - **When:** Agent gọi `PATTERN_INTERSECT` với hai neo A và B trên tập đích đã chỉ định.
  - **Then:** Compiler sinh truy vấn semi-join `EXISTS` theo thứ tự bậc tăng dần không tạo `CartesianProduct`, hoàn tất dưới giới hạn timeout và trả đúng 2 nút đích mà không mất recall do cắt top-k.
- AE2. Strict Minimal Witness Pruning Over Noisy Exploration Trace
  - **Covers:** R7, R8, R10.
  - **Given:** Một lượt truy xuất trên micro-fixture dạng hình thoi có 2 nhánh dư thừa và 4 nút nhiễu đã từng bị duyệt qua trong `G_trace`.
  - **When:** Agent gọi `SUBMIT_WITNESS` và `WitnessClose` thực thi pha 2.
  - **Then:** Mọi nút nhiễu và cạnh dư thừa bị loại bỏ, phép kiểm leave-one-out xác nhận xóa bất kỳ cạnh nào còn lại trong $W^*$ đều phá vỡ thỏa mãn mệnh đề, và chạy lại ngoại tuyến 0-Neo4j cho kết quả giống hệt từng bit.
- AE3. CypherBench Non-Monotone Negation and Large-N Aggregation Parity
  - **Covers:** R4, R7, R8, R11.
  - **Given:** Truy vấn có điều kiện phủ định `NOT EXISTS` hoặc `COUNT` trên số lượng nút lớn hơn `max_witness_nodes`.
  - **When:** Hệ thống chạy theo Regime A và biên dịch kế hoạch sang Cypher chuẩn PSJS.
  - **Then:** `WitnessArtifact` phát ra `AbsenceCertificate` (hoặc giá trị vô hướng chính xác kèm cờ `witness_truncated=True` và mẫu nút có giới hạn), khớp 100% `EX` với câu vàng và không làm gãy regex `get_ps_cypher` do `WITH ... AS ...` đặt sớm.
- AE4. Premature Termination Repair and Budget Exhaustion Fallback
  - **Covers:** R5, R7.
  - **Given:** Agent gọi `SUBMIT_WITNESS` khi còn một mệnh đề `HARD` chưa có dẫn xuất trong `ProvenanceDAG`.
  - **When:** `steps_remaining >= 1` và số lần từ chối nhỏ hơn 2.
  - **Then:** Bộ kiểm chứng từ chối kết thúc và trả `VerificationFeedback` chỉ rõ `clause_id` thiếu bằng chứng; nếu sau đó cạn `max_steps`, `FallbackWitnessSelector` vẫn phát ra `WitnessArtifact` hợp lệ gắn nhãn `PARTIAL_BUDGET_EXHAUSTED` cùng danh sách `unverified_clauses`.
- AE5. Four-Layer Read-Only and Injection Resistance
  - **Covers:** R3, R5, R6.
  - **Given:** Chuỗi đầu vào chứa từ khóa ghi Cypher (`DELETE`, `MERGE`), ký tự đặc biệt Lucene (`BRCA1/2`, `C++`), hoặc đoạn văn bản review có chứa chỉ dẫn tiêm prompt.
  - **When:** Toán tử biên dịch và thực thi trên container chỉ đọc.
  - **Then:** Truy vấn ghi bị chặn ở cả static validator, `EXPLAIN` (`query_type != 'r'`) lẫn cấp engine Neo4j, ký tự Lucene được escape an toàn, văn bản đồ thị bị bọc thẻ dữ liệu không tin cậy, và số lượng node/cạnh của đồ thị không đổi.

### Scope Boundaries

**Outside this product's identity**

- Xây dựng pipeline trích xuất thực thể–quan hệ từ kho văn bản thô để dựng đồ thị mới.
- Cơ chế chẩn đoán khuyết tật đồ thị và tổng hợp cạnh ảo lúc suy luận (Hướng B) hoặc động cơ kiểm soát phân quyền/chính sách theo đường đi (Hướng C).
- Giao diện web người dùng cuối hoặc triển khai SaaS đa khách hàng.

**Deferred to Follow-Up Work**

- Đánh giá mở rộng trên `GraphRAG-Bench` (ICLR 2026) trong phiên bản v2 sau khi chốt kết quả `STaRK` và `CypherBench`.
- Tinh chỉnh trọng số, học tăng cường hoặc chưng cất quỹ đạo (kiểu `ARK` LoRA) cho mô hình nhỏ $\le 8\text{B}$.
- Giao diện MCP server phơi bày engine truy xuất cho các hệ sinh thái agent bên ngoài.
- Bộ nhớ đồ thị hội thoại nhiều lượt tăng dần giữa các phiên người dùng.

---

## Planning Contract

### Key Technical Decisions

- KTD1. **Pin `neo4j:2026.10.2-community` (APOC Core only) với vòng đời container hai pha thay vì RBAC Enterprise.** Neo4j Community Edition không có RBAC `DENY WRITE` và chỉ hỗ trợ 1 database mỗi container, nên ta tách pha nạp chế độ ghi khỏi pha phục vụ chỉ đọc bằng `NEO4J_server_databases_read__only=neo4j` + `RoutingControl.READ` + `EXPLAIN query_type == 'r'`. Bỏ plugin GDS ở pha phục vụ để giữ RAM nhẹ trên máy 30 GiB và dùng `igraph`/Python thuần cho đóng chứng nhân và baseline `PCST` (vì `pcst_fast` lỗi build trên Python 3.13 do ghim `numpy<2`). Đáp ứng R1, R3, R5.
- KTD2. **Giao diện `VectorStore` tối giản với triển khai duy nhất `float16` disk-backed FAISS (`IndexIVFScalarQuantizer(QT_fp16)` + `OnDiskInvertedLists` hoặc `np.memmap` fp16) đa trường (`identity` + `context`) khóa theo định danh miền và bảng ánh xạ `domain_id -> (element_id, labels)`.** Trên Neo4j Community, lưu embedding 1536 chiều dạng `LIST<FLOAT>` 64-bit làm phình `STaRK-MAG` tới ~23 GiB property thô chưa tính HNSW heap, còn `IndexScalarQuantizer(QT_fp16)` không mmap thực sự dưới `IO_FLAG_MMAP` nên vẫn đẩy ~7.65 GiB vào heap RAM. Chốt mô hình embedding open-weight cục bộ mặc định là `Qwen3-Embedding-0.6B` (1024d): chạy trên GPU chỉ trong pha nạp ngoại tuyến khi vLLM đang tắt, và ghim cố định lên CPU cho bước mã hóa câu hỏi trực tuyến (0 VRAM) để tránh xung đột 16 GiB VRAM với vLLM, đồng thời cộng ~2.5 GiB `embedder_ram` vào công thức canh trần RAM. Tách 2 kênh chỉ mục gọn (`identity_channel`: tên/tiêu đề/thuộc tính định danh; `context_channel`: 1 cửa sổ tóm gọn cố định/nút cho mô tả/abstract/review nhằm giữ nguyên quan hệ 1:1 `domain_id -> (element_id, labels)` và chống phình thời gian/đĩa trên 592M token review của `AMAZON`, còn toàn văn review nằm trong sidecar nén cho `INSPECT_NODES`), hợp nhất bằng Field-Aware RRF. Bảng ánh xạ nén `domain_id -> (element_id, labels)` gắn `db_snapshot_id` giúp nạp lại node không cần nhãn qua `NodeByElementIdSeek` mà không bao giờ gây `AllNodesScan`. Loại bỏ adapter Cypher 25 `neo4j_vector.py` thừa khỏi phạm vi v1. Đáp ứng R1, R2, R4.
- KTD3. **Bỏ `pip install stark-qa`, tải trực tiếp từ HuggingFace `snap-stanford/stark` và `megagonlabs/cypherbench` theo commit SHA cố định.** `stark-qa` chính thức giới hạn Python `<3.12` và kéo 23 thư viện dễ xung đột (`colbert-ai`, `ogb`, `PyTDC`), còn `CypherBench` phát hành dạng `SimpleKG` JSON độc lập DBMS nên không bị khóa vào Neo4j `5.20.0`. Tự viết loader Python 3.13 chỉ áp dụng `torch.load(..., weights_only=True)` cho các tệp tensor `.pt`, tải siêu dữ liệu `.pkl` (`node_info.pkl`, từ điển loại) qua `pickle.Unpickler` hạn chế sau khi xác minh commit SHA và SHA-256, đọc `qa/` bằng bộ đọc CSV/text chuẩn, khóa `PRIME` theo `node_idx` (tránh lỗi trùng `id` `stark#28`), giữ toàn văn review `STaRK-AMAZON` trong kho nén sidecar cho `INSPECT_NODES` (chỉ cắt/chia đoạn khi dựng chỉ mục tìm kiếm), dùng ký tự `\x1f` làm dấu tách mảng `LIST[STR]`, và gài cổng parity 100% `EX` trên đồ thị dev cùng cổng parity mù trên cả 7 volume test trước khi niêm phong volume. Đáp ứng R1, R2, R11.
- KTD4. **Khóa đại số 11 toán tử CISC tường minh nhận biết hồ sơ lưu trữ (`SchemaProfiler` $\rho(r)$), hỗ trợ `Soft-Hard PATTERN_INTERSECT`, ghim thực thể `EntityRef` và tách Entity Linking khỏi Symbolic Plan Compilation.** Thống nhất toàn tài liệu đúng 11 toán tử CISC có chữ ký tách bạch (`SCHEMA_INSPECT`, `SAMPLE_VALUES`, `ANCHOR_SEARCH`, `TYPED_EXPAND`, `PATTERN_INTERSECT`, `SET_COMBINE`, `CHECK_ABSENCE`, `AGGREGATE_PROJECT`, `INSPECT_NODES`, `SCORE_SEMANTIC`, `SUBMIT_WITNESS`) nhằm giữ entropy chọn công cụ thấp cho mô hình 14B–20B (theo phát hiện CISC > RISC của `TeGRA`). Dựa trên `schema_profile` (đo một lần lúc nạp `U2`), `ast_compiler.py` tự khóa hướng cạnh hợp lệ duy nhất, cưỡng chế mũi tên đơn chiều `(a)-[r]->(b)` khi hệ số đối xứng $\rho(r) \ge 0.95$ để triệt tiêu toán học lỗi đếm gấp đôi thầm lặng (`CypherBench`), và tự động thử đảo chiều phía server nếu `direction='AUTO'` trả 0 dòng trên quan hệ không đối xứng cùng nhãn. Trong `PATTERN_INTERSECT`, khi `allow_soft_relaxation=True` (mặc định cho `RANKED_ENTITIES`, tắt cho `EXACT_TABLE`), nếu giao cứng $m/m$ neo trả dưới $k_{\min}$ ứng viên, truy vấn phía server tự động mở rộng sang điểm phủ mệnh đề có thứ bậc $(m-1)/m$ kèm bitmask phủ mệnh đề để tránh vách đá 0-recall trên đồ thị bán cấu trúc lai. Cho phép toán tử tiêu thụ tham chiếu thực thể đã ghim `EntityRef(label, domain_id, canonical_name)` lưu trong `ProvenanceDAG` để Regime A biên dịch tập con AST đơn câu chuẩn PSJS (`MATCH`/`OPTIONAL MATCH`/`WHERE` đặt trước `WITH ... AS ...` và một pha `AGGREGATE_PROJECT`) mà không bị đóng băng bởi `$pool_ids`, kèm đường fallback tường minh `psjs_fallback_mode` cho truy vấn đa tầng (`UNION`/`HAVING`/tổng hợp nối tiếp). Đáp ứng R4, R6, R8.
- KTD5. **Chia `WitnessClose` thành Pha 1 (thu thập ràng buộc provenance có lưu trace) và Pha 2 (tối thiểu hóa thuần Python không cần Neo4j) kèm kiểm định tối thiểu theo từng lớp mệnh đề, `WitnessRank` và tự kiểm chứng ngữ nghĩa Regime A.** Ganepola et al. (PVLDB 2026) chỉ bao phủ Core-GQL đơn điệu và chạy truy vấn viết lại trên Neo4j. Ta mở rộng Regime A bằng `GroupWitness` (có ngưỡng mẫu khi `COUNT` lớn), `OptimalityCertificate` (`ARGMAX`), `AbsenceCertificate` (`NOT EXISTS`), kiểm tra phủ `Clause-to-AST` tất định (0 LLM) và `Conditional 1-Row Witness Spot-Check` (hiển thị 1 mẫu chứng nhân tối thiểu ~100 token khi kết quả không rỗng rơi vào vùng rủi ro ngữ nghĩa nhiều quan hệ/fallback/COUNT dị biệt để chặn lỗi *"executing-yet-wrong-rows"* của `CypherGuard`), lưu toàn bộ ràng buộc Pha 1 vào `RetrievalTrace` để Pha 2 chạy lại hoàn toàn ngoại tuyến. Ở Regime B (`STaRK`), mỗi ứng viên top-$K$ nhận một đồ thị con tối thiểu độc lập $W^*(a_i)$ thông qua bài toán phủ mệnh đề tối thiểu (branch-and-bound trên `G_pool` cục bộ $\le 50$ node, fallback `igraph` Steiner) theo sau là cắt tỉa leave-one-out theo thứ tự toàn phần chuẩn hóa `(cost DESC, relevance ASC, canonical_edge_key ASC)` và chiếu thuộc tính tinh gọn $\pi_{S(\Phi)}$. Sau đó **`WitnessRank`** tính điểm liên hợp hai tầng trực tiếp trên tập chứng nhân tối thiểu $W^*(a_i)$: Tầng 1 thuần tất định (0 LLM, chạy lại được hoàn toàn trong `offline_replay.py`) kết hợp $\text{Cov}_{\text{struct}} + \text{Sim}_{\text{multi-field}} - \gamma \cdot \text{ParsimonyCost}$, và Tầng 2 (`witness_rerank_mode='llm_listwise'`) thực hiện đúng 1 lệnh gọi LLM listwise trên top-15 chứng nhân tối thiểu (~2.000–2.800 token tổng cộng, 0 VRAM/RAM phụ thêm, ghi cache SQLite và lưu verdict trong `RetrievalTrace` để replay 0-LLM). `minimality_audit.py` kiểm định theo đúng bất biến của 3 lớp mệnh đề (đơn điệu dương, chứng chỉ phi đơn điệu, mệnh đề `SOFT` Regime B). Đáp ứng R7, R8, R10, R11.
- KTD6. **Hỗ trợ mô hình cục bộ 14B–20B trên RTX 5070 Ti 16 GiB VRAM kèm prefix caching, `xgrammar`, và kiểm soát khóa cache đa quỹ đạo.** Bằng chứng thực nghiệm (`ARK` Table 5, `CypherBench`) chỉ ra ngưỡng sụp đổ năng lực nghiêm trọng ở mô hình $\le 8\text{B}$ training-free (`Qwen3-8B` chỉ đạt 18.4% Hit@1 trên `PRIME`). Chọn `Qwen3-14B` (AWQ/Q4 ~11 GiB, bật tắt `/think`) và `gpt-oss-20b` (MXFP4 MoE ~12.6 GiB, ~133 tok/s) chạy qua vLLM chỉ lắng nghe trên loopback (`--host 127.0.0.1` kèm `--api-key` đọc từ biến môi trường) với `--enable-prefix-caching`, `--kv-cache-dtype fp8` và `xgrammar`, khóa system prompt tĩnh không chứa timestamp, và bắt buộc đưa `seed_i` cùng `trajectory_idx` vào khóa cache SQLite để $n=3$ quỹ đạo không bị replay trùng lặp. Đáp ứng R9, R12, R14.
- KTD7. **Xử lý sạch `CYPHER 5` vs. `get_ps_cypher`, bảo vệ rò rỉ tập test, và khóa cấu hình Neo4j theo hồ sơ RAM.** Luôn chạy `get_ps_cypher()` trước rồi mới gắn tiền tố `CYPHER 5` ở bước thực thi nếu truy vấn vàng dùng `CALL { ... UNION ... }` kiểu cũ. Khóa `terrorist_attack` (tập train) và `STaRK val` cho mọi vòng phát triển/tinh chỉnh; mọi lệnh chạy trên tập test (`flight_accident`, `nba`, 7 đồ thị `CypherBench`, `STaRK test`) đòi hỏi cờ `--allow-test-eval` tường minh. Đáp ứng R11, R12.

### Theoretical Guarantees for Q1 Publication

Bản thiết kế đại số toán tử và đóng chứng nhân được neo chặt vào ba kết quả lý thuyết có thể chứng minh hình thức trong bài báo và kiểm chứng trực tiếp bằng mã nguồn trên bộ micro-fixture:

1. **Định lý 1 (Tính đúng đắn & Độ phức tạp của Biên dịch Toán tử LPG nhận biết lưu trữ):** Dưới hồ sơ đối xứng $\rho(r)$ của `SchemaProfiler` và cơ chế ghim `EntityRef`, mọi biểu thức toán tử thuộc phân mảnh Core-GQL đơn điệu biên dịch sang truy vấn Cypher chuẩn PSJS bảo toàn ngữ nghĩa, không phát sinh nhân đôi cạnh đối xứng ($\rho(r) \ge 0.95$) hay phình fan-out đa nhánh, và thực thi giao mẫu đa neo phía máy chủ theo thứ tự bậc tăng dần với chi phí $O(\min_i \deg(a_i) \cdot k)$ thay vì $O(\prod_i \deg(a_i))$ hoặc mất recall tùy ý do cắt top-$k$ 1-hop phía client.
2. **Định lý 2 (Tính đầy đủ, Tính duy nhất chuẩn hóa & Tính tối thiểu theo lớp mệnh đề của `WitnessClose` hai pha):** Ở Regime A, các mở rộng phi đơn điệu (`AbsenceCertificate`, `OptimalityCertificate`, `GroupWitness`) bảo toàn tính đúng đắn kết quả `EX` và phi dư thừa chứng chỉ; ở Regime B, thuật toán phủ mệnh đề trên vùng cục bộ $|V_{\text{local}}| \le 50$ kết hợp cắt tỉa leave-one-out theo khóa chuẩn hóa dừng trong thời gian đa thức tất định $O(|E_{\text{pool}}| \cdot |\Phi|)$ và phát ra đồ thị con chứng nhân $W^*(a)$ duy nhất, đạt 100% tính tối thiểu theo từng lớp mệnh đề và bất biến từng bit khi replay 0-Neo4j.
3. **Mệnh đề 3 (Bảo toàn tính tối thiểu dưới Bầu chọn Đa quỹ đạo & Tính trội của `WitnessRank`):** Khác với phép hợp đồ thị đa quỹ đạo ($\bigcup_j W^{(j)}$ làm vi phạm $\subseteq_f$-minimality và phình nhiễu tuyến tính theo $n$), bộ bầu chọn phân tầng bảo toàn nghiêm ngặt 100% tính tối thiểu với mọi $n \ge 1$. Đồng thời, chấm điểm ứng viên trên chứng nhân tối thiểu đã chiếu $W^*(a)$ loại bỏ cả dương tính giả thiếu cấu trúc của xếp hạng chỉ theo node lẫn nhiễu pha loãng ngữ cảnh của xếp hạng trên `Full Trace` khi $|G_{\text{trace}}| \gg |W^*(a)|$.

### High-Level Technical Design

#### 1. Component and Data-Flow Architecture

```mermaid
flowchart TB
  subgraph Offline["Offline Data and Index Pipeline"]
    HF["HF Datasets: STaRK + CypherBench"] --> NORM["Schema Normalizer + Review Sidecar + Edge-Array SchemaProfiler + CSV Exporter"]
    NORM --> IMPORT["neo4j-admin Bulk Import"]
    IMPORT --> VOL[("Per-Graph Neo4j Volume + manifest.json (schema_profile)")]
    VOL -->|"Read elementId + labels"| VEC[("Multi-Field Disk-Backed Float16 FAISS + element_id Sidecar")]
  end

  subgraph Online["Online Agentic Retrieval Engine"]
    Q["QueryRequest: Query + output_mode + Budget"] --> ORCH["Agent Orchestrator + ClausePlan (max_steps=10)"]
    LLM["Dual-Tier LLM Adapter: Frontier API / Local vLLM"] <--> ORCH
    CACHE[("Deterministic SQLite Cache")] <--> LLM
    ORCH --> OPS["11-Operator CISC Executor"]
    OPS <--> WM["Immutable WorkingMemory: Pools + ProvenanceDAG"]
    OPS --> COMP["Reciprocity-Safe AST Compiler + 4-Layer Sandbox"]
    COMP --> NEO[("Read-Only Neo4j 2026.10.2 Container")]
    OPS --> VEC
    ORCH --> VER["ClauseVerifier (HARD + Clause-to-AST + 1-Row Spot-Check)"]
    VER -->|"Reject + Repair Feedback"| ORCH
    VER -->|"Pass / Budget Exhausted"| WC1["WitnessClose Phase 1: DB Binding Capture"]
    WC1 --> TRACE[("Self-Contained RetrievalTrace JSONL")]
    TRACE --> WC2["WitnessClose Phase 2 + Tier 1 WitnessRank (Pure Python, 0-LLM)"]
    WC2 -->|"Regime B Optional"| WR2["WitnessRank Tier 2: 1 Batched Listwise Call"]
    LLM <--> WR2
    WR2 -->|"Persist Verdict"| TRACE
    WR2 --> ART["WitnessArtifact"]
    WC2 -->|"Regime A / Tier 1 Only"| ART
  end

  subgraph Eval["Consensus, Generation, and Q1 Evaluation"]
    ART --> VOTE["Multi-Trajectory Consensus Voter n=1..3"]
    VOTE --> GEN["Decoupled AnswerGenerator Interface"]
    VOTE --> SCORE["STaRK + CypherBench EX/PSJS + Minimality Audit"]
    TRACE --> REPLAY["Zero-LLM Offline Ablation Replay"]
    REPLAY --> SCORE
    SCORE --> STAT["McNemar + Paired Randomization + Holm-Bonferroni"]
  end
```

#### 2. Online Retrieval and Verifier-Gated State Machine

```mermaid
stateDiagram-v2
  [*] --> INIT: Load SchemaSummary and manifest.json
  INIT --> PLAN_CLAUSES: Decompose Query into Revisable ClausePlan
  PLAN_CLAUSES --> EXECUTE_OP: Select CISC Operator (t <= T_max)
  EXECUTE_OP --> REVISE_PLAN: Optional plan_revision (0 extra steps, no HARD->SOFT downgrade)
  REVISE_PLAN --> EXECUTE_OP: Update ClausePlan & Continue
  EXECUTE_OP --> EXECUTE_OP: Valid Obs / SchemaRepairError / RepeatedNoopWarning
  EXECUTE_OP --> VERIFY_WITNESS: Agent calls SUBMIT_WITNESS
  VERIFY_WITNESS --> EXECUTE_OP: HARD Missing / Clause-to-AST Fail / 1-Row Spot-Check Pending (rejections < 2 and steps left)
  VERIFY_WITNESS --> FALLBACK_SELECT: Verifier Rejections >= 2 or steps_left == 0
  VERIFY_WITNESS --> WITNESS_CLOSE: All HARD Grounded & Clause-to-AST / Spot-Check Verified
  EXECUTE_OP --> FALLBACK_SELECT: steps_used == T_max or Fatal Timeout/Parse Cap
  FALLBACK_SELECT --> WITNESS_CLOSE: Select Best Candidate Handle
  WITNESS_CLOSE --> VERIFIED_COMPLETE: Grounded Non-Empty WitnessArtifact
  WITNESS_CLOSE --> EMPTY_VERIFIED: Valid Empty DB Result / Count=0
  WITNESS_CLOSE --> PARTIAL_BUDGET_EXHAUSTED: Fallback with unverified_clauses
  WITNESS_CLOSE --> TIMEOUT_FALLBACK: All Attempts Timed Out
  WITNESS_CLOSE --> EMPTY_FAILED: No Valid Pool Produced
  WITNESS_CLOSE --> LLM_PARSE_FAILURE: Malformed Tool Loop Exhausted
  VERIFIED_COMPLETE --> [*]
  EMPTY_VERIFIED --> [*]
  PARTIAL_BUDGET_EXHAUSTED --> [*]
  TIMEOUT_FALLBACK --> [*]
  EMPTY_FAILED --> [*]
  LLM_PARSE_FAILURE --> [*]
```

#### 3. Plan-Driven Two-Regime Witness Closure and Multi-Trajectory Consensus

```mermaid
flowchart TB
  PLAN["QueryRequest.output_mode + Verified ClausePlan + ProvenanceDAG"] --> GATE{"output_mode == RANKED_ENTITIES or Any SOFT Clause?"}
  GATE -->|"No: EXACT_TABLE & All HARD"| RA1["Regime A Phase 1: Execute Verified PSJS Cypher (or Multi-Stage Fallback) + EX/Bindings"]
  GATE -->|"Yes: RANKED_ENTITIES / Hybrid"| RB1["Regime B Phase 1: Extract Bounded G_pool + Multi-Field Candidate Scores"]
  RA1 --> PERSIST[("Persist Phase 1 Bindings in RetrievalTrace")]
  RB1 --> PERSIST
  PERSIST --> RA2["Regime A Phase 2: Pure-Python Group/Optimality/Absence Closure + Set/Bag Canonical Projection"]
  PERSIST --> RB2["Regime B Phase 2: Pure-Python Minimal Hitting Set + Leave-One-Out + Tier 1 WitnessRank (0-LLM)"]
  RB2 --> WR2["Optional Online WitnessRank Tier 2: 1 Batched Listwise Call on Top-15 W*(a) -> Save Verdict to Trace"]
  RA2 --> AUDIT["100% Automated Class-Specific Sufficiency + Minimality Audit"]
  WR2 --> AUDIT
  RB2 --> AUDIT
  AUDIT --> VCHECK{"Multi-Trajectory n > 1?"}
  VCHECK -->|"n = 1"| OUT["Final WitnessArtifact"]
  VCHECK -->|"n > 1 Regime A"| VA["Tier Filter; Column-Invariant EX Clustering; Parsimony Tie-Break"]
  VCHECK -->|"n > 1 Regime B"| VB["Tier Filter; Weighted RRF; Highest-Coverage Minimal Witness Selection"]
  VA --> OUT
  VB --> OUT
```

#### 4. Two-Phase Neo4j Community Container Lifecycle

```mermaid
flowchart TB
  START["Select Target Graph Profile"] --> CHECK["Stop Any Active kg-neo4j Container Gracefully"]
  CHECK --> MODE{"Ingest or Serve?"}
  MODE -->|"Ingest (F1)"| WBOOT["Boot Write-Mode Container on kg_vol_graph"]
    WBOOT --> IDX["Create Constraints + Multi-Field Fulltext + Disk-Backed FAISS/element_id Sidecar + Finalize SchemaProfile + Wait 100% ONLINE"]
  IDX --> PARITY["Run Gold-Query Parity / STaRK Sanity Gate"]
  PARITY --> SEAL["Write Immutable manifest.json + Graceful docker stop"]
  MODE -->|"Serve (F2, F3 online)"| RAM["Assert Host RAM Budget <= 80% of 30 GiB"]
  RAM --> RBOOT["Boot Read-Only Container: read_only=neo4j + tx timeout/mem caps"]
  RBOOT --> CANARY["Verify manifest.json + Write-Rejection Canary + Pagecache Warmup"]
  CANARY --> SERVE["Serve Retrieval / Evaluation Sweep"]
  SERVE --> STOP["Graceful Driver Close + docker stop on Exit/Signal"]
```

#### 5. Directional Operator Algebra and `WitnessArtifact` Grammar Sketch

*Khung phác thảo dưới đây chỉ đóng vai trò định hướng thiết kế hợp đồng dữ liệu và đại số toán tử, không phải đặc tả mã nguồn triển khai.*

```text
QueryRequest := { query: str, output_mode: RANKED_ENTITIES | EXACT_TABLE, budget_config }
EntityRef    := { label: str, domain_id: str|int, canonical_name?: str }

ClausePlan := Clause+
Clause     := { clause_id, type: ANCHOR_ENTITY | STRUCTURAL_REL | ATTRIBUTE_PREDICATE
                               | NEGATION_ABSENCE | AGGREGATION_ORDER | SEMANTIC_TEXT,
                mode: HARD | SOFT, target_role, status: PENDING | GROUNDED | UNVERIFIED }

OperatorCall :=  # 11 explicit CISC operators; each turn may attach optional plan_revision (0 extra steps, no HARD->SOFT downgrade)
  | SCHEMA_INSPECT(entity_types?, rel_types?)
  | SAMPLE_VALUES(label, prop, prefix?, limit=20)
  | ANCHOR_SEARCH(query, labels?, mode='hybrid_rrf'|'bm25'|'dense'|'exact_prop',
                  field_scope='both'|'identity'|'context', prop_filters?, k=15) -> PoolHandle
  | TYPED_EXPAND(pool_id_or_entity_ref, rel_types?, direction='AUTO'|'OUT'|'IN'|'BOTH', target_labels?,
                 max_hops=1..3, edge_filters?, target_filters?, rank_query?, k=25) -> PoolHandle
  | PATTERN_INTERSECT(constraints[2..4], target_label, prop_filters?, rank_query?,
                      allow_soft_relaxation=auto, k=25) -> PoolHandle  # returns exact m/m + graded (m-1)/m mask when relaxed
  | SET_COMBINE(pool_ids[2..], op='INTERSECT'|'UNION'|'DIFF') -> PoolHandle
  | CHECK_ABSENCE(pool_id_or_entity_ref, forbidden_rel, direction, forbidden_target_label?,
                  forbidden_target_pool_id?, edge_filters?) -> (PoolHandle, AbsenceCertificate[])
  | AGGREGATE_PROJECT(pool_id_or_entity_ref_or_plan, optional_expand?, group_by?, agg_fn?, sort_by?,
                      sort_dir?, limit?, return_fields[], distinct_entity=true) -> ScalarOrTableHandle
  | INSPECT_NODES(pool_id, fields?, query_highlight?, max_chars=500, limit=10) -> TextSnippets
  | SCORE_SEMANTIC(pool_id, semantic_query, fields?, mode='hybrid_rrf', top_k=25) -> PoolHandle
  | SUBMIT_WITNESS(target_handle, clause_bindings, candidate_order_handle?, spot_check_ack_hash?) -> VerificationFeedback | WitnessArtifact

WitnessArtifact := {
  trace_id, db_snapshot_id, output_mode: RANKED_ENTITIES | EXACT_TABLE, regime: REGIME_A | REGIME_B,
  completion_status: VERIFIED_COMPLETE | EMPTY_VERIFIED | PARTIAL_BUDGET_EXHAUSTED
                   | TIMEOUT_FALLBACK | EMPTY_FAILED | LLM_PARSE_FAILURE,
  compiled_psjs_cypher?, psjs_fallback_mode?: bool,
  witness_subgraph: { nodes[{domain_id, element_id, labels, projected_props}],
                      edges[{edge_id, src, tgt, rel_type, projected_props}],
                      witness_truncated: bool, group_cardinality? },
  clause_proofs: { positive_bindings[], absence_certificates[], aggregate_results?, unverified_clauses[] },
  ranked_candidates: [{ domain_id, element_id, score, rank, witness_slice }],
  minimality_audit: { passed: bool, by_clause_class: {monotone_positive, non_monotone_cert, soft_semantic},
                      trace_nodes, witness_nodes, compression_ratio }
}
```

### Output Structure

```text
witness-lpg-rag/
├── pyproject.toml
├── configs/
│   ├── neo4j_profiles.yaml
│   ├── models.yaml
│   └── experiments/
│       ├── feasibility_100q.yaml
│       ├── stark_eval.yaml
│       └── cypherbench_eval.yaml
├── docker/
│   ├── Dockerfile.neo4j-community
│   └── docker-compose.neo4j.yaml
├── src/witness_rag/
│   ├── contracts/          # ClausePlan, WitnessArtifact, RetrievalTrace, StateDigest
│   ├── memory/             # Immutable Workspace, CandidatePool, ProvenanceDAG, WitnessLedger
│   ├── infra/              # Container lifecycle manager, manifest sealing, RAM guard, warmup
│   ├── ingest/             # STaRK HF loader, review text sidecar, CypherBench SimpleKG loader, SchemaProfiler, CSV exporter, parity gate
│   ├── neo4j/              # Read-only Bolt adapter, SchemaSymbolRegistry (with reciprocity rho), index/canary checks
│   ├── vector/             # Thin VectorStore protocol, multi-field float16 FAISS/mmap (identity+context) + element_id sidecar (built in U2)
│   ├── compiler/           # Reciprocity-safe AST-to-Cypher compiler, Soft-Hard intersect, PSJS emitter + fallback, 4-layer sandbox
│   ├── operators/          # 11 CISC operators (with enabled_operators allowlist), memoization, untrusted-tag serializer
│   ├── witness/            # Phase 1 provenance capture, Phase 2 minimizer/projector, WitnessRank, class-specific audit, Clause-to-AST & 1-Row Spot-Check verifier
│   ├── llm/                # OpenAI-compatible & local vLLM adapter, prompt builder, schema-repair parser
│   ├── cache/              # Dual-mode SQLite cache (LLM + Neo4j) with secret sanitizer
│   ├── agent/              # Budget-bounded orchestrator, verifier-gated loop, fallback selector
│   ├── voting/             # Multi-trajectory consensus voter (Regime A clustering, Regime B W-RRF)
│   ├── generator/          # Decoupled AnswerGenerator(WitnessArtifact) interface + frozen-reader evaluator hook
│   ├── baselines/          # Compute-matched runners: Hybrid RAG, Free-Form Cypher (n=1..3), ARK-style (n=1..3), official benchmark adapters
│   └── eval/               # STaRK scorer, CypherBench EX/PSJS + gold_provenance AST extractor, downstream_eval, offline replay, stats
├── scripts/
│   ├── ingest_graph.py
│   ├── serve_graph.py
│   ├── precompute_gold_refs.py
│   ├── run_feasibility_100q.py
│   ├── run_experiment.py
│   └── replay_ablations.py
└── tests/
    ├── fixtures/micro_lpg.py
    ├── unit/
    └── integration/
```

### Alternative Approaches Considered

- **Lưu toàn bộ vector embedding bằng `LIST<FLOAT>` 64-bit bên trong Neo4j Community Edition:** Bị loại cho toàn bộ 11 đồ thị vì tiêu tốn ~23 GiB property thô chỉ riêng trên `STaRK-MAG` và vượt biên 30 GiB RAM / 185 GiB đĩa khi xây chỉ mục HNSW; v1 chỉ dùng sidecar `float16` FAISS/`mmap` (loại bỏ adapter Cypher 25 `neo4j_vector.py` thừa).
- **Cho phép agent sinh Cypher tự do (`run_cypher`) với vòng tự sửa lỗi cú pháp:** Bị loại khỏi vòng lặp Hướng A vì phá vỡ tuyến gốc provenance cho `WitnessClose`, làm tăng tỷ lệ sai hướng cạnh/lược đồ trên mô hình 14B–20B, và trùng lặp với hướng `LAST-CQ`/`VeriCypher` đã bão hòa; chỉ giữ trong gói `baselines/` cô lập để đối chiếu Q1.
- **Dùng `G-Retriever` PCST hoặc Neo4j GDS trực tuyến làm thuật toán đóng chứng nhân chính:** Bị loại vì `PCST` xuất ra cây vô hướng phụ thuộc hằng số phạt cạnh $C_e$, không đảm bảo tính tối thiểu theo mệnh đề logic/thuộc tính, còn GDS chiếm JVM heap lớn trên máy 30 GiB; `PCST` thuần Python/`igraph` được giữ làm baseline ablation trực tiếp trong `replay_ablations.py`.

### System-Wide Impact

- **Tài nguyên máy chủ (30 GiB RAM / 185 GiB đĩa / 16 GiB VRAM):** Chạy đồng thời Neo4j + vLLM + sidecar vector + bộ mã hóa truy vấn CPU đòi hỏi ngân sách RAM tường minh (`neo4j_heap + pagecache + vector_mmap + vllm_host + embedder_ram <= 24 GiB`, với `embedder_ram` ~2.5 GiB cho `Qwen3-Embedding-0.6B` chạy CPU trực tuyến để giữ 0 VRAM phụ thêm), giới hạn số quỹ đạo cục bộ song song theo dung lượng KV fp8 còn lại (~3.4–4.5 GiB), và chỉ giữ 1 container Neo4j hoạt động tại một thời điểm.
- **An toàn truy vấn và tiêm prompt gián tiếp:** Văn bản từ review `STaRK-AMAZON` và abstract `MAG` là dữ liệu không tin cậy có thể chứa chỉ dẫn phá vòng lặp tool-calling hoặc cố đóng sớm thẻ `<untrusted_graph_data>`; hệ thống khóa đa lớp gồm escape thẻ ngăn cách trong dữ liệu đồ thị, chỉ dẫn hệ thống coi thẻ là dữ liệu trơ áp dụng thống nhất cho cả Hướng A lẫn các baseline `U7`, cấm Cypher tự do, sandbox `EXPLAIN` 4 tầng và container chỉ đọc cấp engine.
- **Kỷ luật thực nghiệm Q1 chống rò rỉ dữ liệu và sai lệch bộ nhớ đệm:** Mọi biến đổi trên đồ thị tạo `db_snapshot_id` mới nhằm vô hiệu hóa cache cũ chứa `elementId` lỗi thời; không cho phép tối ưu prompt hay ngưỡng trên 7 đồ thị test của `CypherBench`; không bao giờ tính thời gian replay từ cache thành độ trễ hệ thống.

### Risks and Dependencies

| Risk / Dependency | Severity | Mitigation |
|---|---|---|
| Mô hình open-weight cục bộ 14B–20B bị tràn token `/think` hoặc lặp gọi tool sai trên RTX 5070 Ti 16 GiB | High | Chạy cổng khả thi sớm 100 câu (`n=1`, `feasibility_100q.yaml`) ngay sau `U6` trước khi xây `U7`/`U8` và nạp `MAG`/`AMAZON`, bật `xgrammar` + `--enable-prefix-caching` + `--kv-cache-dtype fp8`, hỗ trợ fallback `/no_think` và `repeated_noop_warning`. |
| Mất đồng nhất dữ liệu hoặc sai kiểu `DATE`/`LIST[STR]` khi tự nạp `CypherBench` `SimpleKG` vào Neo4j `2026.10.2` | High | Cổng parity bắt buộc chạy 100% truy vấn vàng trên `terrorist_attack` (dev) so sánh với `megagonlabs/neo4j-with-loader:2.4` và chạy cổng parity mù (chỉ xuất số đếm tổng hợp đạt/lỗi) trên cả 7 volume test trước khi niêm phong. |
| Sai lệch `PSJS` do regex `get_ps_cypher` bị cắt tại `WITH ... AS ...` hoặc hỏng khi có tiền tố `CYPHER 5` | High | Compiler Regime A luôn đẩy mọi `MATCH`/`OPTIONAL MATCH`/`WHERE` lên trước `WITH ... AS ...`, và bộ chấm điểm luôn gọi `get_ps_cypher` trước rồi mới ghép `CYPHER 5` lúc chạy. |
| Phản biện Q1 cho rằng chứng nhân chỉ là vết đi qua của agent (trùng `Think-on-Graph`) | High | Tách hẳn `WitnessClose` thuần tất định khỏi vòng lặp agent, chạy tự động kiểm định tối thiểu theo từng lớp mệnh đề đạt 100% và báo cáo tỷ lệ nén vết-sang-chứng nhân kèm ablation `Full Trace` vs `PCST` vs `Coarse` vs `Fine-Grained`. |
| Khối lượng văn bản `STaRK-AMAZON` (592M token) và cạnh `MAG` (39.8M cạnh) vượt đĩa trống 185 GiB hoặc gây OOM | Medium | Nạp theo trình tự `PRIME` -> `CypherBench dev` -> `MAG` -> `AMAZON`, dùng sidecar `float16` `mmap` cho embedding, giữ toàn văn review trong kho nén sidecar cho `INSPECT_NODES` trong khi chỉ cắt/chia đoạn cho chỉ mục tìm kiếm (kiểm chứng tỷ lệ giữ bằng chứng trên `val`), và dọn file tải thô sau khi niêm phong volume. |
| Sai lệch số câu test `CypherBench` giữa bản HuggingFace (2.348) và bản bài báo (2.488) | Medium | Đối chiếu mã nguồn và commit SHA chính thức của `megagonlabs/cypherbench` ngay trong `U2`, ghi tường minh split được ghim trong `manifest.json` và bảng kết quả bài báo. |

### Sources and Research

- Bản ghi phân tích khoảng trống và lựa chọn Hướng A trong workspace đồng hành: `docs/2026-11-24-graphrag-neo4j-agent-y-tuong.docx`.
- Nền tảng lý thuyết Property Graph & Why-Provenance (trong kho bài báo khảo sát `raw/t1_foundations.jsonl`, `raw/t8_graph_rag.jsonl`): Gheerbrant et al. (PVLDB 2025, GQL/SQL-PGQ formal model), Ganepola et al. (PVLDB 2026, `doi:10.14778/3836663.3836708`, Fine-Grained Why-Provenance for Property Graphs), He et al. (NeurIPS 2024, G-Retriever PCST), Gutiérrez et al. (NeurIPS 2024 / ICML 2025, HippoRAG / HippoRAG 2).
- Tài liệu chính thức Neo4j 2026 CalVer & Python Driver 6.x: Neo4j `2026.10.2-community`, Cypher 25 `SEARCH` clause (thay thế `db.index.{vector,fulltext}.queryNodes` đã deprecated trong 2026.04/2026.10), giới hạn single-DB và `LIST<FLOAT>` của Community Edition, `neo4j>=6.4.1`, mã cảnh báo `GQLSTATUS 03N90` (`CartesianProduct`) và `03N91` (`UnboundedVariableLengthPattern`).
- Chuẩn đánh giá và baseline SOTA 2024–2026: `snap-stanford/stark` (`evaluator.py`, `processed.zip`, `issue #28`), `megagonlabs/cypherbench` (`provenance_subgraph_jaccard_similarity.py`, `execution_accuracy.py`), `ARK` (ACL 2026, $n=3$ voting và local 8B cliff), `CypherGuard` (arXiv:2610.41755, 10/2026, reciprocity double-counting & executing-yet-wrong-rows residual error), `Why Neighborhoods Matter` (arXiv:2605.15109, 05/2026, provenance sufficiency gap), `TeGRA` (2026, CISC > RISC), `HybGRAG` (ACL 2025), `GraphFlow` (NeurIPS 2025).

---

## Implementation Units

### Phase 1: Core Contracts and Neo4j Data Infrastructure

### U1. Project Scaffolding, Typed Contracts, and Immutable Working Memory

- **Goal:** Khởi tạo kho mã nguồn `witness-lpg-rag` chuẩn Python 3.13 và định nghĩa đầy đủ các hợp đồng dữ liệu bất biến (`ClausePlan`, `WitnessArtifact`, `RetrievalTrace`, `StateDigest`) cùng không gian làm việc chia sẻ (`CandidatePool`, `ProvenanceDAG`, `WitnessLedger`).
- **Requirements:** R2, R7, R10, R14.
- **Dependencies:** Không có.
- **Files:**
  - `pyproject.toml`
  - `src/witness_rag/contracts/clauses.py`
  - `src/witness_rag/contracts/witness.py`
  - `src/witness_rag/contracts/trace.py`
  - `src/witness_rag/memory/workspace.py`
  - `src/witness_rag/memory/provenance_dag.py`
  - `tests/unit/test_contracts_memory.py`
- **Approach:**
  1. Khởi tạo gói Python 3.13 thuần với `pydantic>=2`, `neo4j>=6.4.1`, `igraph`, `numpy`, `faiss-cpu`, `huggingface-hub`, `torch`, `sentence-transformers`, `lark`, `httpx`, `tiktoken`, `pytest`, không kéo `stark-qa` hay `pcst_fast` vào môi trường lõi (theo KTD1, KTD2, KTD3; các runner baseline chính thức bên ngoài chạy cách ly bằng container/venv riêng trong `U7`).
  2. Xây dựng các mô hình dữ liệu bất biến cho `QueryRequest` (mang `output_mode: RANKED_ENTITIES | EXACT_TABLE` từ caller theo R8), `EntityRef(label, domain_id, canonical_name)` (theo KTD4), `ClausePlan` (hỗ trợ chỉnh sửa lại giữa chừng qua `plan_revision` cấm hạ cấp `HARD` sang `SOFT`), `WitnessArtifact` (mang cả `witness_subgraph`, `clause_proofs`, `ranked_candidates`, `completion_status` và `minimality_audit` tách theo lớp mệnh đề theo R7), và `RetrievalTrace` (lưu song song `element_id` lẫn định danh miền bất biến theo R2).
  3. Triển khai `Workspace` bất biến có chỉ mục theo bước cấp phát `PoolHandle` (`p_k`) và `ScalarOrTableHandle` (`s_k`), ghi nhật ký thao tác vào `ProvenanceDAG`, và sinh `StateDigest` gọn cho từng lượt quan sát.
  4. Cài bộ lọc làm sạch thông tin bí mật trung tâm áp dụng cho `RetrievalTrace`, cache và báo cáo xuất bản: kết hợp lọc khóa/header (`*_KEY`, `*_PASSWORD`, `*_TOKEN`, `Authorization`, `auth`, `secret`) với che giá trị đệ quy (thay thế chính xác các giá trị bí mật đọc từ biến môi trường cùng regex cho `Bearer`, `sk-`/`hf_`, và URI `://user:pass@`) trên toàn bộ chuỗi tuần tự hóa, metadata HTTP và traceback ngoại lệ (theo R14).
- **Execution note:** Triển khai các mô hình hợp đồng và bộ lọc bảo mật theo hướng test-first vì mọi unit sau đều dựa vào schema này.
- **Patterns to follow:** Dùng mô hình dữ liệu bất biến (`frozen=True`), tách rõ dữ liệu tuần tự hóa JSONL cho replay và bộ lọc che bí mật trung tâm.
- **Test scenarios:**
  - **Happy path:** Khởi tạo `Workspace`, tạo `PoolHandle` và `ScalarOrTableHandle`, nối nút vào `ProvenanceDAG`, xuất `WitnessArtifact` và tuần tự hóa/giải tuần tự hóa vòng tròn sang JSONL giữ nguyên toàn bộ trường và định danh miền.
  - **Edge cases:** `ClausePlan` cập nhật trạng thái mệnh đề từ `PENDING` sang `GROUNDED` hoặc thay đổi vai trò mệnh đề khi `REVISE_PLAN` diễn ra; `WitnessArtifact` biểu diễn đúng `EMPTY_VERIFIED` và `PARTIAL_BUDGET_EXHAUSTED` kèm `unverified_clauses`.
  - **Error and failure paths:** Từ chối `WitnessArtifact` thiếu `db_snapshot_id` hoặc mang `completion_status` không hợp lệ; kiểm chứng serializer chặn/cắt bỏ chuỗi giống khóa API hoặc mật khẩu Neo4j khi ghi `RetrievalTrace`.
- **Verification:** Mọi unit test trong `tests/unit/test_contracts_memory.py` đạt 100%, kiểm tra kiểu tĩnh sạch lỗi và schema JSON của mọi hợp đồng ổn định.

### U2. Benchmark Ingestion, Normalization, Parity Gate, and Neo4j Container Lifecycle

- **Goal:** Xây dựng pipeline tải, chuẩn hóa, nạp hàng loạt đồ thị `STaRK` và `CypherBench` vào các volume `Neo4j 2026.10.2-community` riêng biệt, kèm chỉ mục toàn văn, chỉ mục vector sidecar `float16`, cổng kiểm chứng tương đương truy vấn vàng và trình quản lý vòng đời container hai pha.
- **Requirements:** R1, R2, R3, R14.
- **Dependencies:** U1.
- **Files:**
  - `docker/Dockerfile.neo4j-community`
  - `docker/docker-compose.neo4j.yaml`
  - `configs/neo4j_profiles.yaml`
  - `src/witness_rag/vector/protocol.py`
  - `src/witness_rag/vector/faiss_mmap.py`
  - `src/witness_rag/ingest/stark_loader.py`
  - `src/witness_rag/ingest/cypherbench_loader.py`
  - `src/witness_rag/ingest/csv_exporter.py`
  - `src/witness_rag/ingest/schema_profiler.py`
  - `src/witness_rag/ingest/parity_gate.py`
  - `src/witness_rag/infra/container_manager.py`
  - `scripts/ingest_graph.py`
  - `scripts/serve_graph.py`
  - `tests/integration/test_ingest_lifecycle.py`
- **Approach:**
  1. Đóng gói `Dockerfile.neo4j-community` dựa trên `neo4j:2026.10.2-community` kèm jar APOC Core khớp phiên bản với danh sách cho phép thủ tục tối thiểu (`NEO4J_dbms_security_procedures_allowlist`), tắt `dbms.security.allow_csv_import_from_file_urls`, `apoc.import.file.enabled` và `apoc.export.file.enabled`; trong `docker-compose.neo4j.yaml` gắn cổng `7474`/`7687` tuyệt đối lên `127.0.0.1`, chạy container phục vụ trên mạng Docker nội bộ không có egress ra ngoài, và bắt buộc `${NEO4J_AUTH:?}` từ biến môi trường không có mật khẩu mặc định và không truyền mật khẩu dạng plaintext trên dòng lệnh `docker run -e` (theo KTD1, R3, R14).
  2. Triển khai `vector/protocol.py` và `vector/faiss_mmap.py` ngay trong `U2` (giải quyết phụ thuộc trực tiếp khi nạp, để `U3` chỉ tiêu thụ ở chế độ đọc): dựng chỉ mục vector `float16` disk-backed (`IndexIVFScalarQuantizer(QT_fp16)` kèm `OnDiskInvertedLists` hoặc `np.memmap` fp16 — không dùng `IndexScalarQuantizer` + `IO_FLAG_MMAP` vì tải toàn bộ vào heap RAM) cho 2 kênh tách bạch (`identity_channel`: tên/tiêu đề/thuộc tính định danh; `context_channel`: 1 cửa sổ tóm gọn cố định/nút cho mô tả/abstract/review nhằm giữ nguyên quan hệ 1:1 `domain_id -> (element_id, labels)` và tránh phình 592M token review của `AMAZON`) bằng `Qwen3-Embedding-0.6B` (1024d, chỉ dùng GPU khi vLLM đang tắt), đồng thời sinh bảng ánh xạ nén `domain_id -> (element_id, labels)` gắn `db_snapshot_id` cạnh chỉ mục FAISS để truy xuất lại node qua `NodeByElementIdSeek` không gây `AllNodesScan` (theo KTD2).
  3. Viết `stark_loader.py` tải trực tiếp `processed.zip` và `qa/` từ HuggingFace `snap-stanford/stark` theo commit SHA cố định: chỉ dùng `torch.load(..., weights_only=True)` cho các tệp tensor `.pt` (`edge_index.pt`, `node_types.pt`, `edge_types.pt`), nạp `.pkl` (`node_info.pkl`, từ điển loại) qua `pickle.Unpickler` hạn chế sau kiểm tra SHA-256, đọc `qa/` bằng CSV/text reader chuẩn, khóa node bằng `node_idx` (tránh lỗi trùng `id` của `PRIME`), ánh xạ song ánh nhãn/quan hệ có ký tự đặc biệt sang `SNAKE_CASE`, gắn `is_candidate`; với `STaRK-AMAZON`, giữ toàn văn review trong kho nén sidecar khóa theo `node_idx` cho `INSPECT_NODES`, chỉ cắt cửa sổ cố định khi dựng `context_channel` và kiểm tra tỷ lệ giữ bằng chứng trên tập `val` trước khi niêm phong (theo KTD3).
  4. Viết `cypherbench_loader.py` đọc `SimpleKG` JSON và `schemas/`, bảo toàn kiểu `STR`/`INT`/`FLOAT`/`DATE`/`LIST[STR]` với dấu tách mảng `\x1f`, xuất CSV chuẩn RFC-4180 và nạp bằng `neo4j-admin database import full --bad-tolerance=0`.
  5. Viết `schema_profiler.py` tính toán trực tiếp trên mảng cạnh ngoại tuyến ngay trong pha chuẩn hóa `U2` (không chạy Cypher quét 39.8M cạnh trên `STaRK-MAG` tránh timeout/OOM) và lưu `schema_profile` vào `manifest.json`: chữ ký kiểu cạnh có hướng `(SrcLabel)-[r]->(DstLabel)` kèm số lượng, hệ số đối xứng theo từng bộ ba $\rho(Src, r, Dst)$, hồ sơ fan-out (`median_out_deg`, `p99_out_deg`, `is_many_to_one`, `has_self_loops`), và top-3 giá trị mẫu phổ biến cho các thuộc tính phân loại (enum) phục vụ `SchemaSummary` và `ast_compiler.py` (KTD4).
  6. Triển khai `container_manager.py` chạy hai pha: pha ghi tạo ràng buộc, chỉ mục toàn văn đa trường (`identity`/`context`), build vector sidecar `float16` đa trường + bảng ánh xạ `domain_id -> (element_id, labels)`, chạy `schema_profiler.py`, chờ 100% chỉ mục `ONLINE`, chạy `parity_gate.py` (100% khớp `EX` trên truy vấn vàng `terrorist_attack` so với chuẩn Megagon cộng cổng parity mù trên cả 7 volume test chỉ xuất số đếm tổng hợp đạt/lỗi và lỗi kiểu dữ liệu, không ghi nội dung truy vấn/kết quả), ghi `manifest.json` chuẩn hóa đủ trường (`db_snapshot_id`, `db_uuid`, `schema_hash`, `embedding_model_id`, `embedding_dim`, `dataset_commit_sha`, `schema_profile`) rồi `docker stop --time 60`; pha phục vụ kiểm tra trần `neo4j_heap + pagecache + vector_mmap + vllm_host + embedder_ram <= 24 GiB` (80% của 30 GiB RAM) trước khi khởi động với `NEO4J_server_databases_read__only=neo4j`, chạy canary từ chối ghi và warmup pagecache.
- **Execution note:** Xác minh sớm bằng smoke/integration test trên đồ thị nhỏ `terrorist_attack` (1,6k node) và lát con `STaRK-PRIME` trước khi chạy cổng khả thi 100 câu sau `U6`; chỉ nạp các đồ thị lớn `MAG`, `AMAZON` và 7 volume test `CypherBench` sau khi vượt cổng khả thi 100 câu.
- **Patterns to follow:** Tách biệt tệp cấu hình hồ sơ RAM (`configs/neo4j_profiles.yaml`) theo kích thước đồ thị và không bao giờ dùng `docker kill`.
- **Test scenarios:**
  - **Happy path:** Nạp một đồ thị `SimpleKG` mẫu và lát con `STaRK`, xuất CSV, chạy `neo4j-admin`, tạo chỉ mục + sidecar FAISS `float16` đa trường + bảng `domain_id -> (element_id, labels)` + `schema_profile` ($\rho(r)$, fan-out, top-3 enum), xác minh `manifest.json` sinh đủ 7 trường khóa, sau đó khởi động lại ở chế độ chỉ đọc thành công.
  - **Edge cases:** Giá trị `LIST[STR]` chứa dấu phẩy, dấu chấm phẩy và dấu ngoặc kép được bảo toàn nguyên vẹn nhờ dấu tách `\x1f`; khóa node `PRIME` trùng thuộc tính `id` ngoài không bị ghi đè nhờ khóa theo `node_idx`; review `AMAZON` dài được giữ nguyên vẹn trong kho nén sidecar trong khi chỉ mục tìm kiếm chỉ nhận bản đã chia đoạn/cắt gọn.
  - **Error and failure paths:** Phát hiện tệp CSV hỏng làm dừng cứng (`--bad-tolerance=0`); lệnh ghi canary `CREATE (:__ReadOnlyCanary__)` ở pha phục vụ bắt buộc bị Neo4j từ chối; cấu hình RAM (tính cả `embedder_ram`) vượt 80% tổng RAM máy chủ bị chặn ngay trước khi khởi chạy container; khởi chạy container thất bại rõ ràng khi biến môi trường `NEO4J_AUTH` chưa được thiết lập.
  - **Integration scenarios:** Chạy `parity_gate.py` trên đồ thị dev `terrorist_attack` đạt 100% khớp `EX` cho toàn bộ truy vấn vàng (bao gồm câu có `DATE`, `LIST[STR]`, `OPTIONAL MATCH` và `CALL { ... UNION ... }`), và chạy cổng parity mù trên từng volume test trước khi niêm phong xác nhận đầu ra không chứa văn bản câu hỏi hay đáp án.
- **Verification:** Volume Neo4j của `terrorist_attack` và `STaRK-PRIME` niêm phong sạch với `manifest.json`, cổng parity đạt 100%, và đổi container chỉ đọc qua `serve_graph.py` hoàn tất không lỗi log.

---

### Phase 2: Safe LPG Execution Engine and Deterministic Witness Closure

### U3. Read-Only Neo4j Adapter, Schema Registry, 4-Layer Cypher Sandbox, and Shared Micro-Fixtures

- **Goal:** Xây dựng lớp truy cập dữ liệu an toàn tuyệt đối gồm Bolt adapter chỉ đọc, sổ đăng ký lược đồ song ánh, kết nối đọc-chỉ với `VectorStore` (`float16` FAISS/`mmap` từ `U2` cùng bộ mã hóa truy vấn CPU), bộ biên dịch AST-sang-Cypher chuẩn PSJS (có ghim `EntityRef` và fallback đa tầng), cổng kiểm soát thực thi 4 tầng và bộ 6 micro-fixture tổng hợp dùng chung cho `U3`–`U5`.
- **Requirements:** R2, R3, R4, R5, R8.
- **Dependencies:** U1, U2.
- **Files:**
  - `src/witness_rag/neo4j/client.py`
  - `src/witness_rag/neo4j/schema_registry.py`
  - `src/witness_rag/compiler/ast_compiler.py`
  - `src/witness_rag/compiler/sandbox.py`
  - `tests/fixtures/micro_lpg.py`
  - `tests/unit/test_compiler_sandbox.py`
  - `tests/integration/test_neo4j_sandbox.py`
- **Approach:**
  1. Dựng sớm bộ `tests/fixtures/micro_lpg.py` ngay trong `U3` (để `U3`, `U4`, `U5` dùng chung theo đúng thứ tự phụ thuộc; `U5` chỉ tiêu thụ chỉ đọc) gồm 6 đồ thị tổng hợp kiểm định toán học: (a) đồ thị hình thoi 2 đường đi dư thừa + nút nhiễu (gồm ca cạnh đối xứng $\rho(Src,r,Dst) = 1.0$ và cặp nhãn đa quan hệ), (b) đồ thị hub 50.000 cạnh + 2 nút giao, (c) đồ thị phủ định `NOT EXISTS` và `OPTIONAL MATCH ... IS NULL`, (d) đồ thị tổng hợp `COUNT` / `AVG` / `ARGMAX` vượt `max_witness_nodes`, (e) đồ thị đa thành phần rời cho `UNION`, và (f) đồ thị có `LIST[STR]` + ngày `DATE` + cạnh đa trọng.
  2. `client.py` chỉ dùng `RoutingControl.READ` / `execute_read`, tự đối chiếu `db_uuid` và `schema_hash` của server với `manifest.json` lúc kết nối, đồng thời cưỡng chế timeout giao dịch theo cấu hình.
  3. `schema_registry.py` đọc trực tiếp `schema_profile` từ `manifest.json` kết hợp nội soi lược đồ sống: quản lý chữ ký cạnh có hướng `(Src)-[Rel {props}]->(Dst)`, hệ số đối xứng theo bộ ba $\rho(Src, r, Dst)$, hồ sơ fan-out, top-3 giá trị mẫu enum và ánh xạ song ánh tên gốc <-> `SNAKE_CASE` cho compiler.
  4. Tầng đọc vector tiêu thụ trực tiếp `vector/faiss_mmap.py` disk-backed đa trường (`identity_channel` + `context_channel`) của `U2` ở chế độ chỉ đọc: kiểm tra khớp `embedding_model_id`, `embedding_dim`, `db_snapshot_id` từ `manifest.json`, ghim mã hóa truy vấn trực tuyến `Qwen3-Embedding-0.6B` lên CPU (0 VRAM), và dùng bảng ánh xạ 1:1 `domain_id -> (element_id, labels)` để nạp lại node không cần nhãn qua `WHERE elementId(n) IN $eids` (`NodeByElementIdSeek`) mà không bao giờ gây `AllNodesScan` (theo KTD2).
  5. `ast_compiler.py` biên dịch biểu thức toán tử có kiểu (hỗ trợ cả `PoolHandle` lẫn thực thể đã ghim `EntityRef`) sang Cypher tham số hóa hoàn toàn (`$params`) dựa trên `schema_profile` theo hai chế độ tách bạch:
     - **Chế độ thực thi trực tuyến & bảo vệ $\rho(Src, r, Dst)$:** Tự động khóa hướng duy nhất theo lược đồ; cưỡng chế mẫu có hướng `(a)-[r]->(b)` cho phép duyệt có neo khi $\rho \ge 0.999$ (dùng `DISTINCT` trên mẫu vô hướng khi $0.95 \le \rho < 0.999$ để không rơi cạnh bất đối xứng), chèn `elementId(a) < elementId(b)` phá đối xứng cho phép đếm cặp đối xứng không neo; hỗ trợ probe đảo chiều tự động phía server (0 lượt LLM) nếu `direction='AUTO'` trả 0 dòng trên quan hệ cùng nhãn không đối xứng; dùng `EXISTS { MATCH ... }` xếp theo bậc neo tăng dần cho `PATTERN_INTERSECT` chống bùng nổ hub và biên dịch `Soft-Hard PATTERN_INTERSECT` (nới lỏng $(m-1)/m$ theo nguyên lý Pigeonhole dạng `CALL { ... UNION ... }` chỉ gieo từ đúng 2 neo bậc thấp nhất $\{a_1, a_2\}$ kèm trần mở rộng từng nhánh `max_branch_expand`, bỏ qua nhánh vượt ngưỡng hub khi $m=2$, bảo toàn cận $O(\min_i \deg(a_i)\cdot k)$).
     - **Chế độ Regime A (`PSJS`):** Biên dịch tập con AST đơn câu chuẩn PSJS (`MATCH`/`OPTIONAL MATCH`/`WHERE` phạm vi ngoài có biến nút/cạnh tường minh đặt trước mọi `WITH ... AS ...` và một pha `AGGREGATE_PROJECT`, không đóng băng `$pool_ids` nhờ `EntityRef`) để `get_ps_cypher()` và Pha 1 nhìn thấy trọn vẹn nút và cạnh chứng nhân; với kế hoạch đa tầng (`UNION`, `HAVING`, tổng hợp nối tiếp) nằm ngoài tập con đơn câu, compiler kích hoạt đường fallback tường minh (`psjs_fallback_mode=True`) giữ nguyên độ chính xác `EX`, đồng thời tự động sinh `UNWIND` cho `LIST[STR]` và `WITH DISTINCT n` cho khử trùng thực thể (theo KTD4).
  6. `sandbox.py` thực thi đủ 4 tầng: chặn từ khóa ghi, `LOAD CSV`, mọi lệnh `CALL <procedure>(...)` ngoài danh sách thủ tục chỉ đọc tối thiểu (vẫn giữ hợp lệ subquery `CALL { ... }`) và mẫu độ dài không chặn trên (`*`, `+`), escape ký tự đặc biệt Lucene (`BRCA1/2`, `C++`, `10"`), chạy `EXPLAIN` kiểm tra `query_type == 'r'`, từ chối `03N91`, `AllNodesScan` và `CartesianProduct` (`03N90`) trừ ngoại lệ tra cứu đơn thực thể (`EstimatedRows <= 4`), và bắt ngoại lệ quá hạn/bộ nhớ thành tín hiệu có cấu trúc.
- **Patterns to follow:** Không bao giờ nối chuỗi dữ liệu từ LLM vào Cypher; mọi lỗi kiểm tra lược đồ hoặc sandbox đều trả về đối tượng lỗi có gợi ý sửa cụ thể cho agent.
- **Test scenarios:**
  - **Happy path:** Biên dịch chuỗi `ANCHOR_SEARCH -> EntityRef -> PATTERN_INTERSECT -> AGGREGATE_PROJECT` thành Cypher tham số hóa chuẩn PSJS vượt qua cổng `EXPLAIN`; tìm kiếm vector không lọc nhãn qua `faiss_mmap.py` + bảng `element_id` nạp lại node bằng `NodeByElementIdSeek` không gây `AllNodesScan`.
  - **Edge cases:** `Covers AE5.` Chuỗi fulltext chứa `BRCA1/2`, `IL-6`, `10"`, `C++` được escape không gây lỗi phân tích Lucene; truy vấn so sánh 2 thực thể đơn (`EstimatedRows <= 4`) được cổng `EXPLAIN` cho phép trong khi tích Đề-các lớn bị chặn; kế hoạch `UNION`/`HAVING` đa tầng kích hoạt `psjs_fallback_mode=True` sạch sẽ; `manifest.json` sai `embedding_model_id` bị chặn lúc khởi tạo.
  - **Error and failure paths:** `Covers AE5.` Bơm `DELETE`, `MERGE`, `LOAD CSV FROM 'http://...'`, `CALL apoc.cypher.doIt`, `CALL apoc.cypher.run`, `CALL apoc.load.json`, `CALL dbms.listConfig`, đường dẫn `[*]` không chặn trên hoặc truy vấn quét toàn đồ thị `AllNodesScan` đều bị chặn ở tầng static hoặc `EXPLAIN` với mã lý do tường minh.
  - **Integration scenarios:** `Covers AE1.` Thực thi `PATTERN_INTERSECT` trên micro-fixture hub 50.000 cạnh trong `tests/fixtures/micro_lpg.py`, xác nhận kế hoạch `EXPLAIN` không chứa `CartesianProduct`, chạy hoàn tất dưới timeout và trả về chính xác giao tập đích.
- **Verification:** Toàn bộ unit test compiler/sandbox và integration test trên Neo4j chỉ đọc với 6 micro-fixture đạt 100%, xác nhận không có truy vấn ghi, `AllNodesScan` hay tích Đề-các nguy hiểm lọt qua 4 tầng bảo vệ.

### U4. Compact 11-Operator CISC Executor and Progressive-Disclosure Observation Builder

- **Goal:** Triển khai đầy đủ 11 toán tử CISC tường minh trên `WorkingMemory` (kèm cơ chế bật/tắt `enabled_operators` cho ablation và hỗ trợ ghim `EntityRef`), ghi nhớ kết quả trong cùng quỹ đạo, kiểm soát tràn hub/cắt ngắn và bộ tuần tự hóa quan sát tiết lộ tiến triển an toàn chống vượt rào thẻ tiêm prompt.
- **Requirements:** R4, R6, R8, R10, R13.
- **Dependencies:** U1, U3.
- **Files:**
  - `src/witness_rag/operators/registry.py`
  - `src/witness_rag/operators/executor.py`
  - `src/witness_rag/operators/observation.py`
  - `tests/unit/test_operators.py`
  - `tests/integration/test_operators_microfixtures.py`
- **Approach:**
  1. Cài đặt đủ 11 toán tử CISC phẳng tường minh dùng handle và `EntityRef` (`SCHEMA_INSPECT`, `SAMPLE_VALUES`, `ANCHOR_SEARCH`, `TYPED_EXPAND`, `PATTERN_INTERSECT`, `SET_COMBINE`, `CHECK_ABSENCE`, `AGGREGATE_PROJECT`, `INSPECT_NODES`, `SCORE_SEMANTIC`, `SUBMIT_WITNESS` hook) theo KTD4; `registry.py` nhận danh sách cấu hình `enabled_operators` để bật/tắt từng toán tử phục vụ thí nghiệm ablation (R13) và từ chối rõ ràng khi agent gọi toán tử đang tắt.
  2. `ANCHOR_SEARCH` hợp nhất BM25 đa trường qua Cypher 25 `SEARCH ... FULLTEXT INDEX` với vector đa trường (`identity_channel` + `context_channel`, điều khiển bằng `field_scope`) từ `U2`/`U3` bằng Field-Aware RRF, hỗ trợ bật/tắt từng kênh cho ablation (`bm25` / `dense` / `hybrid_rrf` / `exact_prop`) và trả kèm `EntityRef` cho ứng viên đã giải nhập nhằng; `PATTERN_INTERSECT` tự động đặt `allow_soft_relaxation=True` cho phiên `RANKED_ENTITIES` (trả kèm bitmask phủ mệnh đề cho ứng viên $m/m$ và $(m-1)/m$) và `False` cho phiên `EXACT_TABLE`; `INSPECT_NODES` đọc văn bản đầy đủ từ kho nén sidecar cho `STaRK-AMAZON` (KTD3).
  3. Mọi lời gọi toán tử đều băm tham số chuẩn hóa để memoize trong phạm vi quỹ đạo (miễn trừ riêng `SUBMIT_WITNESS` để hỗ trợ luồng xác nhận `spot_check_ack_hash` mà không deadlock; phát `repeated_noop_warning` khi lặp lại các toán tử khác), cập nhật bất biến `CandidatePool` / `ProvenanceDAG` / `G_pool` (lưu các `EntityRef` đã ghim) và ghi nhận `AbsenceCertificate` khi `CHECK_ABSENCE` chạy.
  4. `observation.py` áp trần token (2.000 token/lượt qua `tiktoken`), cắt bỏ thuộc tính vector dài `>128`, trích đoạn văn bản quanh từ khóa truy vấn trong `INSPECT_NODES`, thoát (escape) mọi chuỗi `<untrusted_graph_data>` / `</untrusted_graph_data>` có sẵn trong văn bản nguồn trước khi bọc bằng thẻ `<untrusted_graph_data>...</untrusted_graph_data>` (hàm bọc này được dùng chung cho cả các baseline ở `U7`), và luôn đính kèm `StateDigest`, `truncated`, `total_matched`, `observed_degree`, `hub_explosion_warning` hoặc gợi ý chẩn đoán khi giao tập rỗng.
- **Patterns to follow:** Tách rạch ròi thực thi toán tử (trả bản ghi có cấu trúc đầy đủ vào `ProvenanceDAG`) khỏi trình bày quan sát gọn cho LLM.
- **Test scenarios:**
  - **Happy path:** Chạy chuỗi `ANCHOR_SEARCH -> TYPED_EXPAND -> PATTERN_INTERSECT -> CHECK_ABSENCE -> AGGREGATE_PROJECT` trên micro-fixture Neo4j, xác nhận mỗi bước cấp handle mới, ghi đúng nút/cạnh và `EntityRef` vào `ProvenanceDAG` và trả `StateDigest` chính xác.
  - **Edge cases:** Gọi lặp hệt cùng một toán tử với tham số chuẩn hóa tương đương không gửi truy vấn thứ hai tới Neo4j mà trả kết quả memoize kèm `repeated_noop_warning=True`; `TYPED_EXPAND` gặp hub vượt ngưỡng phát `hub_explosion_warning` kèm `observed_degree` và `truncated=True`; `PATTERN_INTERSECT` ra rỗng trả chẩn đoán bậc từng neo; cấu hình `enabled_operators` tắt `PATTERN_INTERSECT` ẩn toán tử khỏi schema và từ chối lời gọi bằng mã lỗi tường minh.
  - **Error and failure paths:** Gọi toán tử với nhãn hoặc tên thuộc tính không tồn tại trả về `SchemaRepairError` gợi ý ký hiệu hợp lệ gần nhất từ `SchemaSymbolRegistry`; gọi `INSPECT_NODES` trên node chứa mảng embedding 1024 chiều và chuỗi tiêm prompt chứa sẵn thẻ đóng `</untrusted_graph_data>` xác nhận embedding bị lọc sạch và thẻ đóng bị escape hoàn toàn bên trong khối `<untrusted_graph_data>`.
  - **Integration scenarios:** Đối chứng `ANCHOR_SEARCH` ở 3 chế độ `bm25`, `dense`, `hybrid_rrf` trên lát đồ thị mẫu đảm bảo RRF kết hợp đúng cả khớp từ khóa chính xác lẫn đồng nghĩa ngữ nghĩa.
- **Verification:** Mọi unit và integration test của 11 toán tử xanh hoàn toàn, quan sát luôn nằm dưới trần token và `ProvenanceDAG` ghi đủ tuyến gốc cho `U5`.

### U5. Two-Regime Deterministic Witness Closure, Clause Verifier, and Class-Specific Minimality Audit

- **Goal:** Xây dựng bộ kiểm chứng mệnh đề tất định (`ClauseVerifier`), bộ đóng chứng nhân hai chế độ tách Pha 1 (thu ràng buộc Neo4j có lưu trace) và Pha 2 (tối thiểu hóa thuần Python hoàn toàn ngoại tuyến), và bộ kiểm định tự động 100% tính tối thiểu nghiêm ngặt theo đúng bất biến của từng lớp mệnh đề trên bộ 6 micro-fixture tổng hợp từ `U3`.
- **Requirements:** R7, R8, R10, R11.
- **Dependencies:** U1, U3, U4.
- **Files:**
  - `src/witness_rag/witness/verifier.py`
  - `src/witness_rag/witness/regime_a.py`
  - `src/witness_rag/witness/regime_b.py`
  - `src/witness_rag/witness/witness_rank.py`
  - `src/witness_rag/witness/minimality_audit.py`
  - `src/witness_rag/witness/pcst_baseline.py`
  - `tests/unit/test_witness_closure.py`
  - `tests/integration/test_witness_microfixtures.py`
- **Approach:**
  1. Tiêu thụ chỉ đọc bộ 6 đồ thị tổng hợp `tests/fixtures/micro_lpg.py` đã xây hoàn chỉnh ở `U3` (đã gồm ca quan hệ đối xứng $\rho = 1.0$ và cặp nhãn đa quan hệ) để phát triển test-first cho toàn bộ quy trình đóng, kiểm chứng và xếp hạng chứng nhân.
  2. Triển khai `verifier.py` kiểm tra mọi mệnh đề `HARD` trong `ClausePlan` trước khi chấp nhận `SUBMIT_WITNESS`, trả `VerificationFeedback` chỉ rõ `clause_id` thiếu bằng chứng (giới hạn tối đa 2 lần sửa theo F2), và định tuyến Regime A hay Regime B thuần túy từ `QueryRequest.output_mode` kết hợp cấu trúc `ClausePlan`. Riêng ở Regime A, bổ sung 2 chốt chặn trong `VERIFY_WITNESS` chống lỗi *"executing-yet-wrong-rows"*: (a) **Kiểm tra phủ `Clause-to-AST` tất định (0 LLM)** bảo đảm mọi `EntityRef`, `NEGATION_ABSENCE`, `ATTRIBUTE_PREDICATE`, `AGGREGATION_ORDER` đều gắn vào nút AST đang hoạt động của `compiled_psjs_cypher`, và (b) **Kiểm chứng mẫu chứng nhân 1 dòng có điều kiện (`Conditional 1-Row Witness Spot-Check`)** kích hoạt theo vị từ tất định (cặp nhãn có $\ge 2$ loại cạnh, `psjs_fallback_mode=True`, `COUNT` vượt trần lược đồ hoặc rủi ro $\rho$), chạy 1 truy vấn mẫu `LIMIT 1` lấy đúng 1 bộ ràng buộc chứng nhân (~80–120 token) kèm mã băm truy vấn biên dịch; khi agent gửi lại `SUBMIT_WITNESS(..., spot_check_ack_hash=<hash>)` khớp mã băm (được miễn memoization), verifier chấp nhận ngay và tái sử dụng kết quả Pha 1 đã đệm (tính trong cùng trần 2 lần từ chối verifier).
  3. Triển khai `regime_a.py` tách hai pha theo KTD5: Pha 1 thực thi truy vấn Cypher chuẩn PSJS đã kiểm chứng (hoặc đường fallback đa tầng `psjs_fallback_mode=True` cho `UNION`/`HAVING`/tổng hợp nối tiếp), thu tập kết quả `EX` và các ràng buộc why-provenance tinh gọn (kiểu Ganepola) cùng ràng buộc phi đơn điệu (`GroupWitness` có ngưỡng mẫu khi `COUNT` lớn, `OptimalityCertificate` cho `ORDER BY ... LIMIT 1`, `AbsenceCertificate` cho `NOT EXISTS`), rồi lưu nguyên vào `RetrievalTrace`; Pha 2 dựng `WitnessArtifact` thuần Python tách bạch `compiled_psjs_cypher` (toàn bộ ràng buộc cho `PSJS` chính thức) với `witness_subgraph` $W^*$ (một dẫn xuất tối thiểu chuẩn hóa cho mỗi dòng đầu ra phân biệt dưới `DISTINCT`, toàn bộ dẫn xuất dưới ngữ nghĩa túi) cùng phép chiếu thuộc tính tinh gọn $\pi_{S(\Phi)}$.
  4. Triển khai `regime_b.py` và `witness_rank.py` theo KTD5: Pha 1 lưu đồ thị ứng viên bị chặn `G_pool` và điểm mệnh đề đa trường vào `RetrievalTrace`; Pha 2 chạy hoàn toàn ngoại tuyến cho từng ứng viên top-$K$, giải bài toán phủ mệnh đề tối thiểu (branch-and-bound chính xác trên vùng lân cận cục bộ $\le 50$ node, fallback `igraph` directed Steiner tree), tiếp theo cắt tỉa leave-one-out tất định theo thứ tự chuẩn hóa `(cost DESC, relevance ASC, canonical_edge_key ASC)` và chiếu thuộc tính tinh gọn $\pi_{S(\Phi)}$. Sau đó `witness_rank.py` thực thi **`WitnessRank` hai tầng** trên tập chứng nhân tối thiểu $W^*(a_i)$: Tầng 1 thuần tất định (0 LLM, tái lập 100% trong `offline_replay.py`) tính $\alpha \cdot \text{Cov}_{\text{struct}} + \beta_{\text{det}} \cdot \text{Sim}_{\text{multi-field}} - \gamma \cdot \text{ParsimonyCost}$, và Tầng 2 (`witness_rerank_mode='llm_listwise'`) đóng gói top-15 $W^*(a_i)$ (~2.000–2.800 token tổng cộng) vào đúng 1 lệnh gọi LLM listwise có cấu trúc (được tiêm adapter từ `U6`, lưu verdict vào `RetrievalTrace` & cache SQLite để replay 0-LLM).
  5. Triển khai `minimality_audit.py` chạy tự động theo 3 bất biến tách biệt theo lớp mệnh đề và xuất báo cáo phân tầng `by_clause_class`: (i) **Lớp đơn điệu dương** — kiểm tra đầy đủ và tối thiểu nghiêm ngặt $\subseteq_f$-minimal (bỏ bất kỳ cạnh/thuộc tính nào đều làm vi phạm mệnh đề), (ii) **Lớp chứng chỉ phi đơn điệu** (`AbsenceCertificate`, `OptimalityCertificate`, `GroupWitness` bị cắt mẫu) — kiểm tra tính phi dư thừa của từng chứng chỉ và nhất quán lực lượng/ngưỡng cắt mẫu (`witness_truncated` + `group_cardinality`), và (iii) **Lớp mệnh đề `SOFT` Regime B** — kiểm tra bất biến bảo toàn điểm/ngưỡng Pha 1 trên đồ thị con cắt tỉa thay vì áp thử nghiệm đơn điệu cứng; đồng thời cài `pcst_baseline.py` thuần Python/`igraph` phục vụ ablation (KTD1).
- **Execution note:** Unit này chứa đóng góp thuật toán lõi cho bài báo Q1; phát triển theo hướng test-first trực tiếp trên 6 đồ thị `micro_lpg.py` từ `U3` trước khi nối vào vòng lặp LLM.
- **Patterns to follow:** Không bao giờ để Pha 2 gọi Neo4j hoặc dùng thứ tự duyệt `set` không tất định; mọi khóa sắp xếp cạnh/nút đều chuẩn hóa theo `(domain_id, rel_type, edge_id)`.
- **Test scenarios:**
  - **Happy path:** `Covers AE2.` Trên micro-fixture hình thoi có 2 nhánh dư thừa và 4 nút nhiễu trong `G_trace`, Pha 2 của Regime B trả đúng đồ thị con tối thiểu 1 nhánh, `minimality_audit` đạt `passed=True` trên cả lớp đơn điệu lẫn `SOFT` và tính đúng `compression_ratio`.
  - **Edge cases:** `Covers AE3.` Truy vấn `NOT EXISTS` phát `AbsenceCertificate` hợp lệ vượt qua bất biến lớp chứng chỉ phi đơn điệu; truy vấn `COUNT` với tập nhóm lớn hơn `max_witness_nodes` trả đúng giá trị `COUNT` kèm `witness_truncated=True`, `group_cardinality` và mẫu nút có giới hạn vượt qua kiểm tra nhất quán cắt mẫu; truy vấn `UNION` giữ nhiều thành phần liên thông hợp lệ; chạy lại Pha 2 với client Neo4j bị vô hiệu hóa cho `WitnessArtifact` giống hệt từng bit.
  - **Error and failure paths:** `ClauseVerifier` chặn `SUBMIT_WITNESS` khi một mệnh đề `HARD` chưa được chứng minh hoặc handle mục tiêu rỗng không khớp cờ `EMPTY_VERIFIED`; kiểm chứng `minimality_audit` bắt lỗi ngay nếu cố tình tiêm một cạnh dư thừa vào chứng nhân đơn điệu, tiêm chứng chỉ trùng lặp vào `AbsenceCertificate`, hoặc làm tụt điểm mệnh đề `SOFT` dưới ngưỡng Pha 1.
  - **Integration scenarios:** Chạy trọn vẹn Pha 1 -> lưu `RetrievalTrace` -> Pha 2 trên cả 6 micro-fixture trong Neo4j chỉ đọc, kiểm tra `PSJS` và `EX` đạt 100% trên toàn bộ truy vấn chuẩn Regime A.
- **Verification:** 100% pass trên bộ micro-fixture, 100% pass ở `minimality_audit` trên cả 3 lớp mệnh đề, và kiểm chứng bit-identical khi replay ngoại tuyến không có kết nối Neo4j.

---

### Phase 3: Agentic Orchestration, Local/API LLM Serving, and Consensus Voting

### U6. Dual-Tier LLM Adapter, Deterministic Cache, Verifier-Gated Agent Orchestrator, and Early 100q Feasibility Gate

- **Goal:** Triển khai lớp giao tiếp LLM hai tầng (API OpenAI-compatible và vLLM cục bộ trên RTX 5070 Ti 16 GiB VRAM), bộ nhớ đệm SQLite tất định có chế độ tách riêng benchmark độ trễ lạnh, vòng lặp agent có ràng buộc ngân sách kèm cơ chế phục hồi lỗi và `FallbackWitnessSelector`, và chạy cổng dừng khả thi sớm 100 câu (`n=1`) ngay sau khi xong `U6` trước khi xây `U7`/`U8` hay nạp `MAG`/`AMAZON`.
- **Requirements:** R4, R5, R6, R7, R9, R12, R13, R14.
- **Dependencies:** U1, U4, U5.
- **Files:**
  - `configs/models.yaml`
  - `configs/experiments/feasibility_100q.yaml`
  - `src/witness_rag/llm/adapter.py`
  - `src/witness_rag/llm/prompts.py`
  - `src/witness_rag/llm/parser.py`
  - `src/witness_rag/cache/sqlite_cache.py`
  - `src/witness_rag/agent/orchestrator.py`
  - `src/witness_rag/agent/fallback.py`
  - `scripts/run_feasibility_100q.py`
  - `tests/unit/test_agent_orchestrator.py`
- **Approach:**
  1. `adapter.py` hỗ trợ chung API thương mại (`gpt-4o`, `gpt-4.1`) và vLLM cục bộ (`Qwen3-14B` AWQ/Q4, `gpt-oss-20b` MXFP4) qua chuẩn OpenAI tool-calling với `xgrammar` (KTD6), cấu hình `configs/models.yaml` chỉ lưu tên biến môi trường (`api_key_env`) và khởi chạy vLLM cục bộ với `--host 127.0.0.1` + `--api-key` từ biến môi trường (R14), tự động tách hạch toán `prompt_tokens`, `completion_tokens`, `thinking_tokens`, `embedding_tokens` và độ trễ thuần LLM.
  2. `prompts.py` dựng system prompt tĩnh chứa `SchemaSummary` (kèm bảng hướng cạnh có độ đối xứng $\rho(r)$ và top-3 giá trị mẫu enum từ `schema_profile` giúp giảm bước thăm dò thừa), đặc tả chính xác các toán tử được bật từ `enabled_operators` (mặc định đủ 11 toán tử theo R4/R13), và chỉ dẫn hệ thống tường minh coi mọi nội dung bên trong thẻ `<untrusted_graph_data>...</untrusted_graph_data>` là dữ liệu trơ không bao giờ thực thi như chỉ lệnh; prompt không chứa timestamp hay ID ngẫu nhiên để tận dụng tối đa `--enable-prefix-caching` trên vLLM.
  3. `parser.py` xác thực nghiêm tham số tool-call theo schema Pydantic (kèm trường tùy chọn `plan_revision` không cho phép hạ cấp mệnh đề `HARD` sang `SOFT`, và loại bỏ hoàn toàn tham số `output_mode` khỏi `SUBMIT_WITNESS` theo R8); khi LLM trả lỗi định dạng sẽ gửi tối đa 2 thông điệp sửa lược đồ trước khi kết thúc với trạng thái `LLM_PARSE_FAILURE`.
  4. `sqlite_cache.py` cài 3 chế độ tường minh (`read_write`, `read_only`, `record_only` dùng cho lát đo độ trễ lạnh theo R12), khóa cache gồm `(model_id, prompt_hash, params_hash, seed, trajectory_idx, db_snapshot_id)` (trong đó `prompt_hash` tự động phản ánh tập `enabled_operators` của ablation R13 và bao phủ cả lượt gọi `WitnessRank` listwise của `U5`) nhằm vừa tái lập vừa tránh replay trùng giữa $n=3$ quỹ đạo (KTD6), và chạy bộ lọc che bí mật trước khi ghi (R14).
  5. `orchestrator.py` thực thi máy trạng thái hữu hạn F2 nhận `QueryRequest` (có `output_mode` do caller truyền) với ngân sách cứng thích ứng (`max_steps=10` dừng sớm ngay khi `SUBMIT_WITNESS` đạt kiểm chứng, giới hạn số lần từ chối verifier + `1-Row Witness Spot-Check` $= 2$, giới hạn số lần `REVISE_PLAN`, giới hạn node chạm tới và token), cho phép agent đính kèm `plan_revision` ngay trên lượt gọi toán tử (0 bước phụ, cấm hạ cấp `HARD -> SOFT`), nối Tầng 2 `WitnessRank` listwise cho Regime B (ghi verdict vào `RetrievalTrace` và tính đủ vào ngân sách token/độ trễ), và gọi `fallback.py` khi cạn bước/timeout để luôn xuất `WitnessArtifact` hợp lệ có phân loại `completion_status` đầy đủ.
  6. `scripts/run_feasibility_100q.py` + `configs/experiments/feasibility_100q.yaml` chạy cổng dừng khả thi sớm (`n=1`, 50 câu `STaRK-PRIME` + 50 câu `CypherBench` dev) ngay sau `U6` để kiểm chứng tỷ lệ parse tool-call `>= 98%`, 0 OOM VRAM/RAM (tính cả `embedder_ram` CPU), và 100% pass `minimality_audit` trước khi tiếp tục sang `U7`, `U8` và nạp các đồ thị lớn.
- **Patterns to follow:** Dùng mock LLM tất định trong unit test để kiểm thử mọi nhánh máy trạng thái (chấp nhận, từ chối verifier, `REVISE_PLAN`, sửa lỗi parse, cạn ngân sách, timeout, cache hit/miss) mà không tốn API.
- **Test scenarios:**
  - **Happy path:** Kịch bản mock LLM phân rã `ClausePlan`, gọi 3 toán tử rồi `SUBMIT_WITNESS`, vượt qua `ClauseVerifier`, xuất `WitnessArtifact` mang trạng thái `VERIFIED_COMPLETE` và ghi trọn `RetrievalTrace`.
  - **Edge cases:** `Covers AE4.` Agent gọi `SUBMIT_WITNESS` sớm khi thiếu bằng chứng 1 mệnh đề `HARD` bị từ chối và sửa thành công ở bước kế tiếp; `plan_revision` bổ sung hoặc tinh chỉnh mệnh đề tiêu tốn 0 lượt ngân sách; kịch bản cạn `max_steps` kích hoạt `FallbackWitnessSelector` xuất `PARTIAL_BUDGET_EXHAUSTED` kèm `unverified_clauses`; chế độ `record_only` bỏ qua đọc cache nhưng vẫn ghi trace và đo độ trễ thực; đổi `trajectory_idx` hoặc `enabled_operators` không bao giờ đọc nhầm bản ghi cache khác.
  - **Error and failure paths:** 3 lượt liên tiếp LLM xuất JSON tool-call hỏng kết thúc gọn với `LLM_PARSE_FAILURE`; `plan_revision` cố hạ cấp mệnh đề `HARD` sang `SOFT` bị `orchestrator.py` từ chối ngay; lỗi timeout Neo4j trên toàn bộ lượt thử dẫn tới `TIMEOUT_FALLBACK` thay vì sập tiến trình; cố ghi `OPENAI_API_KEY` trong metadata cache bị sanitizer chặn sạch.
- **Verification:** Toàn bộ unit test máy trạng thái, cache và parser đạt 100%, kiểm tra hệ thống prompt tĩnh giữ nguyên prefix byte-for-byte giữa các truy vấn trên cùng đồ thị, và chạy thành công cổng khả thi sớm `scripts/run_feasibility_100q.py` (`>= 98%` parse, không OOM) trước khi chuyển sang `U7`.

### U7. Multi-Trajectory Consensus Voting, Decoupled Answer Generator, and Compute-Matched Baselines

- **Goal:** Xây dựng bộ bầu chọn đa quỹ đạo ($n \in \{1, 2, 3\}$) bảo toàn tính tối thiểu chứng nhân, giao diện đầu đọc đóng băng `AnswerGenerator(WitnessArtifact)` tách rời khỏi tầng truy xuất (nối trực tiếp vào đánh giá downstream `R15` của `U8`), và bộ runner baseline công bằng ngân sách (gồm cả baseline cô lập cùng chỉ mục, runner chính thức chưa chỉnh sửa cho mỗi benchmark và lát đối chứng embedding chuẩn trên `STaRK-PRIME`).
- **Requirements:** R9, R10, R11, R12, R13, R15.
- **Dependencies:** U5, U6.
- **Files:**
  - `src/witness_rag/voting/consensus.py`
  - `src/witness_rag/generator/reader.py`
  - `src/witness_rag/baselines/hybrid_rag.py`
  - `src/witness_rag/baselines/freeform_cypher.py`
  - `src/witness_rag/baselines/ark_style_agent.py`
  - `src/witness_rag/baselines/official_runners.py`
  - `tests/unit/test_voting_baselines.py`
- **Approach:**
  1. `consensus.py` triển khai bầu chọn có thứ bậc cho $n \in \{1, 2, 3\}$: luôn lọc tầng lỗi (`LLM_PARSE_FAILURE`, `EMPTY_FAILED`, `TIMEOUT_FALLBACK`) trước khi bầu; với Regime A gom cụm kết quả theo tương đương `EX` bất biến hoán vị cột (dùng hàm `to_hashable` chuẩn `CypherBench`) và phá hòa bằng độ gọn nhỏ nhất $|W^*|$; với Regime B xếp hạng ứng viên bằng Weighted RRF theo tỷ lệ phủ mệnh đề và chọn duy nhất lát chứng nhân tối thiểu tốt nhất (tuyệt đối không lấy hợp đồ thị các quỹ đạo để bảo toàn $\subseteq_f$-minimality theo R9).
  2. Giới hạn mức song song cục bộ khi $n=3$ theo ngân sách KV cache của GPU (`max_concurrent_trajectories` trong `configs/models.yaml`) để tránh OOM trên RTX 5070 Ti 16 GiB (KTD6).
  3. `reader.py` cài giao diện đầu đọc đóng băng `AnswerGenerator(query, WitnessArtifact | FullTraceContext)` nhận ngữ cảnh tuần tự hóa có kiểm soát (đếm chính xác `context_tokens` qua `tiktoken`, áp dụng cắt gọt đầu–đuôi tất định `<= max_model_len - 1024` và concurrency=1 trên vLLM cục bộ — dùng thống nhất cho cả `Full-Trace Rerank` của R13 nhằm không OOM KV cache hay gán oan `score=0`, và với `CypherBench` R15 chỉ chấm trên lát phi tổng hợp hoặc truyền cùng `aggregate_results` ngang hàng cho mọi biến thể) và xuất câu trả lời chuẩn hóa phục vụ `downstream_eval.py` ở `U8` (`R15`), hoàn toàn không nối ngược vào vòng truy xuất.
  4. Gói `baselines/` cài bộ runner công bằng ngân sách suy luận ($n \in \{1, 3\}$, cùng quyền đọc `SchemaSummary`, cùng giới hạn bước `max_steps=10`, cùng `Neo4j` sandbox, `VectorStore`, `LLM` adapter, bộ bọc dữ liệu `<untrusted_graph_data>` có escape thẻ đóng từ `U4` và bảng đo chi phí): (a) `hybrid_rag.py` (BM25 + dense vector không có đồ thị, có tùy chọn chạy lát đối chứng embedding chuẩn `text-embedding-ada-002`/`text-embedding-3-large` trên `STaRK-PRIME` theo R13), (b) `freeform_cypher.py` (Text-to-Cypher tự sửa qua sandbox 4 tầng với cùng giới hạn bước và bầu chọn tự nhất quán $n \in \{1, 3\}$ gom cụm theo `EX`), (c) `ark_style_agent.py` (agent 2 công cụ lân cận 1-hop + tìm văn bản khớp ngân sách bước và bầu chọn $n \in \{1, 3\}$ không có `PATTERN_INTERSECT` hay `WitnessClose`), và (d) `official_runners.py` (bộ bọc gọi ít nhất một runner baseline chính thức chưa chỉnh sửa từ kho `snap-stanford/stark` — tải và dọn sạch cache tuần tự từng đồ thị `prime` $\rightarrow$ `mag` $\rightarrow$ `amazon` để giữ dưới trần 185 GiB đĩa — và từ `megagonlabs/cypherbench` chạy trên instance cấu hình `db.query.default_language=CYPHER_5` hoặc `megagonlabs/neo4j-with-loader:2.4` tránh lỗi cú pháp Cypher 25, trong môi trường venv/container cách ly giữ sạch Python 3.13).
- **Patterns to follow:** Mọi baseline đều trả về đúng định dạng kết quả đánh giá dùng chung (kèm `prompt_tokens`, `completion_tokens`, `thinking_tokens`, `db_calls`, `n_trajectories`) để bộ chấm điểm `U8` so sánh công bằng trên cùng ngân sách và cùng `db_snapshot_id`.
- **Test scenarios:**
  - **Happy path:** Với $n=3$ quỹ đạo Regime A có 2 kết quả giống nhau sau hoán vị thứ tự cột và 1 kết quả sai, voter gom đúng cụm 2 phiếu và chọn chứng nhân nhỏ hơn; với Regime B, voter tính đúng W-RRF và trả lát chứng nhân tối thiểu đạt `minimality_audit.passed=True`; `freeform_cypher.py` và `ark_style_agent.py` chạy được cả $n=1$ lẫn $n=3$ với cùng giới hạn bước như Hướng A.
  - **Edge cases:** 2 quỹ đạo bị `TIMEOUT_FALLBACK` và 1 quỹ đạo `VERIFIED_COMPLETE` thì voter loại 2 quỹ đạo lỗi và chọn quỹ đạo hợp lệ thay vì cho phiếu hòa sai; cả 3 quỹ đạo rỗng hợp lệ trả `EMPTY_VERIFIED`; `official_runners.py` ánh xạ đầu ra chuẩn về đúng bảng `domain_id` / `EX` mà không kéo phụ thuộc xung đột vào môi trường lõi.
  - **Error and failure paths:** `freeform_cypher.py` vẫn bị sandbox 4 tầng chặn khi LLM sinh lệnh ghi; `AnswerGenerator` từ chối đầu vào thiếu ngữ cảnh hợp lệ hoặc vượt trần ngữ cảnh cấu hình; dữ liệu đồ thị trong mọi baseline đều bị escape và bọc `<untrusted_graph_data>`.
- **Verification:** Unit test cho consensus voter, `AnswerGenerator` và toàn bộ các baseline (gồm khớp ngân sách $n=1/n=3$ và wrapper runner chính thức) đạt 100%, xác nhận chứng nhân sau bầu chọn $n=3$ luôn vượt qua kiểm định tối thiểu.

---

### Phase 4: Q1 Evaluation Harness, Offline Ablation Replay, and Feasibility Gates

### U8. STaRK/CypherBench Evaluators, Gold Provenance Oracle, Downstream Reader Eval, Zero-LLM Replay, and Statistical Rigor

- **Goal:** Hoàn thiện bộ chấm điểm chính thức `STaRK` và `CypherBench` (xử lý chuẩn `get_ps_cypher` + `CYPHER 5`), bộ trích xuất đối chiếu vàng OpenCypher AST (`gold_provenance.py`) sinh tệp `gold_references.jsonl` cho `Fine-Grained Witness F1/Jaccard` và replay 0-Neo4j, bộ đánh giá đầu đọc đóng băng `downstream_eval.py` nối trực tiếp với `AnswerGenerator` của `U7` (`R15`), động cơ replay ablation hoàn toàn ngoại tuyến (0 LLM, 0 Neo4j), kiểm định thống kê chuẩn Q1 và các kịch bản CLI vận hành toàn bộ sweep thực nghiệm.
- **Requirements:** R10, R11, R12, R13, R14, R15.
- **Dependencies:** U2, U5, U6, U7.
- **Files:**
  - `src/witness_rag/eval/stark_eval.py`
  - `src/witness_rag/eval/gold_provenance.py`
  - `src/witness_rag/eval/cypherbench_eval.py`
  - `src/witness_rag/eval/downstream_eval.py`
  - `src/witness_rag/eval/offline_replay.py`
  - `src/witness_rag/eval/stats.py`
  - `configs/experiments/stark_eval.yaml`
  - `configs/experiments/cypherbench_eval.yaml`
  - `scripts/precompute_gold_refs.py`
  - `scripts/run_experiment.py`
  - `scripts/replay_ablations.py`
  - `tests/unit/test_evaluators_stats.py`
  - `tests/integration/test_offline_replay_e2e.py`
- **Approach:**
  1. `stark_eval.py` triển khai bộ tính `Hit@1`, `Hit@3`, `Hit@5`, `Recall@20`, `MRR` bằng NumPy thuần khớp tuyệt đối logic `snap-stanford/stark` (chỉ tính trên tập `candidate_ids` của từng đồ thị, bỏ qua phần tử trùng lặp trong xếp hạng và gán 0 cho câu lỗi mà không xóa mẫu khỏi mẫu số theo R11).
  2. `gold_provenance.py` và `scripts/precompute_gold_refs.py` dùng **ngữ pháp `lark` Earley gọn chuyên biệt cho các mẫu Core-GQL đơn điệu của `CypherBench`** có bước tiêm biến cạnh/đường dẫn tổng hợp (`__e_i`, `relationships(__p_i)`) để viết lại và thu trực tiếp tập `(nodes, edges, referenced_properties)` vàng (khớp ngữ nghĩa tập/túi `DISTINCT` với `witness_subgraph` $W^*$ của `U5`) song song với kết quả `EX` và `PSJS` chính thức trên Neo4j chỉ đọc một lần duy nhất, rồi lưu thành tệp tham chiếu bất biến `gold_references.jsonl` gắn `db_snapshot_id` (những câu phi đơn điệu, câu chứa `EXISTS { ... }` nội tuyến hoặc ngoài ngữ pháp mẫu được gắn cờ `fine_grained_eligible=False` kèm báo cáo % bao phủ trên tập dev và chấm bằng `EX`/`PSJS`/nén/kiểm định tối thiểu theo lớp). Nhờ tệp này, `offline_replay.py` chấm được đầy đủ `EX`, `PSJS` và `Fine-Grained Witness F1/Jaccard` ở chế độ 0-LLM / 0-Neo4j mà không cần kết nối lại DB.
  3. `cypherbench_eval.py` tích hợp công thức chuẩn `EX` (bất biến hoán vị cột) và `PSJS` chính thức trên tập `elementId` node, bắt buộc chạy `get_ps_cypher()` trước rồi mới gắn tiền tố `CYPHER 5` ở bước thực thi nếu cần (KTD7), đồng thời tiêu thụ `gold_references.jsonl` để tính `Fine-Grained Witness Jaccard/F1` (nút + cạnh + thuộc tính chiếu trên phân mảnh Core-GQL đơn điệu), tỷ lệ nén vết-sang-chứng nhân và tỷ lệ đạt `minimality_audit` tách theo lớp mệnh đề.
  4. `downstream_eval.py` nối trực tiếp `AnswerGenerator` (`src/witness_rag/generator/reader.py` của `U7`) vào quy trình đánh giá `R15`: chạy một đầu đọc đóng băng cố định trên lát phân tầng (stratified slice 200 câu/benchmark) để đối chiếu chính xác độ chính xác khôi phục đáp án (`answer_ids` / `EX` answers) và mức giảm token ngữ cảnh đầu vào giữa `WitnessArtifact` tối thiểu so với `Full Trace`, `PCST` và `Coarse Witness`, kèm kiểm định McNemar / non-inferiority.
  5. `offline_replay.py` và `scripts/replay_ablations.py` đọc các `RetrievalTrace` JSONL đã ghi cùng `gold_references.jsonl`, ngắt hoàn toàn kết nối LLM và Neo4j, chạy lại Pha 2 của `WitnessClose` + Tầng 1 tất định `WitnessRank` với 4 cấu hình (`Full Trace`, `PCST`, `Coarse Witness`, `Fine-Grained Witness`) để tạo bảng ablation tái lập 0-chi-phí (R10); còn ma trận ablation **tái xếp hạng 4 đầu vào** (`No Rerank` vs `Node-Only Rerank` vs `Full-Trace Rerank` vs `Minimal-Witness Rerank` — R13) chạy trên `run_experiment.py` dùng lại `RetrievalTrace` cố định kết hợp cache SQLite để chứng minh trực tiếp Mệnh đề 3.
  6. `stats.py` tính khoảng tin cậy Wilson 95%, kiểm định McNemar chính xác cho các thước đo nhị phân (`Hit@1`, `EX`, độ chính xác khôi phục đáp án downstream), kiểm định paired randomization ($B=10.000$) cho thước đo liên tục (`MRR`, `Recall@20`, `PSJS`, `Fine-Grained Witness F1`, token reduction), và hiệu chỉnh đa kiểm định Holm–Bonferroni theo từng họ giả thuyết (R12).
  7. `scripts/run_experiment.py` hỗ trợ cấu hình `enabled_operators` cho toàn bộ ma trận ablation tắt từng toán tử, cấu hình khớp ngân sách $n \in \{1, 3\}$ cho toàn bộ baseline + lát đối chứng embedding chuẩn `STaRK-PRIME` (R13), khóa chống rò rỉ tập test bằng cờ tường minh `--allow-test-eval` (mặc định chỉ cho chạy trên `terrorist_attack` dev và `STaRK val` theo KTD7), hỗ trợ khôi phục checkpoint từ JSONL nếu chạy dài bị gián đoạn, tách lát đo độ trễ lạnh (`record_only` 100 câu) khỏi cache tái lập, đưa toàn bộ báo cáo JSONL/JSON/CSV của `run_experiment.py` và `replay_ablations.py` qua bộ lọc làm sạch bí mật của `U1` (R14), và mở rộng báo cáo từ cổng khả thi `feasibility_100q.yaml` (đã qua cổng sớm ở `U6`) sang toàn bộ sweep Q1.
- **Patterns to follow:** Mọi kết quả đánh giá đều xuất đồng thời JSONL cấp truy vấn (phục vụ kiểm định ghép cặp) và bảng tóm tắt JSON/CSV kèm `git_sha`, `db_snapshot_id`, `model_id` và thống kê token chi tiết.
- **Test scenarios:**
  - **Happy path:** Bộ chấm `stark_eval.py` khớp tuyệt đối các ca tham chiếu của `snap-stanford/stark` trên danh sách có và không có `candidate_ids`; `gold_provenance.py` phân tích đúng mẫu Core-GQL đơn điệu và sinh đủ `(nodes, edges, referenced_properties)` trong `gold_references.jsonl`; `cypherbench_eval.py` tính đúng `EX`, `PSJS` (kể cả câu có `CALL { ... UNION ... }` cần `CYPHER 5`) và `Fine-Grained Witness F1`; `downstream_eval.py` chạy `AnswerGenerator` với mock reader so sánh đúng `WitnessArtifact` vs `Full Trace`; `stats.py` xuất đúng p-value McNemar, randomization và ngưỡng Holm–Bonferroni.
  - **Edge cases:** Truy vấn `CypherBench` có phủ định hoặc tổng hợp phức tạp được `gold_provenance.py` gắn `fine_grained_eligible=False` sạch sẽ thay vì crash parser; một truy vấn thất bại (`EMPTY_FAILED` hoặc `LLM_PARSE_FAILURE`) vẫn được giữ nguyên trong mẫu số với điểm 0 và hiển thị trong bảng phân tách nguyên nhân lỗi; chạy `run_experiment.py` trên tập test mà thiếu cờ `--allow-test-eval` bị chặn ngay lúc khởi chạy.
  - **Error and failure paths:** `offline_replay.py` tự kiểm tra không tồn tại bất kỳ lời gọi mạng/Bolt nào trong quá trình replay và báo lỗi nếu `RetrievalTrace` thiếu ràng buộc Pha 1 hoặc `gold_references.jsonl` lệch `db_snapshot_id`; kiểm thử bảo mật xác nhận báo cáo lỗi `TIMEOUT_FALLBACK`/`LLM_PARSE_FAILURE` của `run_experiment.py` không rò rỉ `Bearer` token, khóa API hay URI `bolt://user:pass@` (R14).
  - **Integration scenarios:** Chạy end-to-end tiền tính `gold_references.jsonl` -> một lượt truy vấn nhỏ -> lưu `RetrievalTrace` -> ngắt Neo4j và LLM -> chạy `replay_ablations.py` cho cả 4 biến thể (`Full Trace`, `PCST`, `Coarse`, `Fine-Grained`) và kiểm tra `downstream_eval.py`, xác nhận `Fine-Grained` đạt 100% `minimality_audit` với số nút và token ngữ cảnh nhỏ hơn rõ rệt `Full Trace`.
- **Verification:** Toàn bộ unit test và integration test replay xanh 100%; tiền tính `gold_references.jsonl` hoàn tất không lỗi trên đồ thị dev; hoàn tất chạy đối chứng compute-matched ($n \in \{1, 3\}$) và đánh giá đầu đọc đóng băng `R15` cho bộ bảng số liệu Q1.

---

## Verification Contract

| Requirement / Flow / Example | Verification Target | Evidence Type |
|---|---|---|
| R1, R2, R3, F1 | `U2` parity gate trên `terrorist_attack` (100% khớp `EX`) + parity mù 7 volume test + kiểm tra giữ bằng chứng `AMAZON val` + sanity check `STaRK` + write-rejection canary | Integration test + `manifest.json` |
| R4, R5, R6, AE1, AE5 | `U3`, `U4` 6 micro-fixture, 4 tầng sandbox, `NodeByElementIdSeek` cho FAISS, escape Lucene, hub `PATTERN_INTERSECT`, `enabled_operators`, lọc embedding & escape thẻ `<untrusted_graph_data>` | Unit + Neo4j integration test |
| R7, R8, R10, AE2, AE3 | `U5` 6 micro-fixture tổng hợp (từ `U3`), 100% `minimality_audit` theo 3 lớp mệnh đề, bit-identical zero-Neo4j replay Pha 2 | Unit + integration test |
| R9, R12, R14, F2, AE4 | `U6` mock state machine, `REVISE_PLAN`, từ chối verifier & fallback ngân sách, tách khóa cache đa quỹ đạo, sanitizer bí mật, **cổng khả thi sớm 100 câu (`n=1`)** | Unit test + early 100q feasibility report |
| R9, R11, R12, R13, R15, F3 | `U7`, `U8` consensus voter $n=3$, baseline khớp ngân sách + official runners + lát embedding `PRIME`, `gold_provenance.py` (`gold_references.jsonl`), `downstream_eval.py` đầu đọc đóng băng, `STaRK`/`CypherBench` scorer + ablation `enabled_operators` + Holm–Bonferroni | Unit + E2E offline replay + Q1 sweep & downstream reports |

## Definition of Done

1. Toàn bộ unit test (`tests/unit/`) và integration test (`tests/integration/` trên 6 micro-fixture Neo4j chỉ đọc từ `U3` và đồ thị dev `terrorist_attack`) chạy xanh 100%, không bỏ qua ca kiểm thử nào.
2. Cổng parity nạp dữ liệu đạt 100% khớp `EX` trên truy vấn vàng `terrorist_attack`, vượt cổng parity mù trên cả 7 volume test và 100% kiểm tra định danh bất biến trên `STaRK`; mọi volume Neo4j đã niêm phong `manifest.json` (đủ 7 trường khóa gồm `schema_profile`), tiền tính `gold_references.jsonl` gắn `db_snapshot_id` và vượt qua canary chỉ đọc.
3. `WitnessClose` đạt 100% kiểm định tự động tính tối thiểu nghiêm ngặt theo đúng bất biến từng lớp mệnh đề trên bộ micro-fixture và chạy lại ngoại tuyến 0-LLM / 0-Neo4j cho kết quả giống hệt từng bit.
4. Cổng khả thi sớm 100 câu (`scripts/run_feasibility_100q.py` + `configs/experiments/feasibility_100q.yaml` trên 50 `STaRK-PRIME` + 50 `CypherBench` dev) đã vượt qua ngay sau `U6` trên workstation RTX 5070 Ti 16 GiB VRAM với tỷ lệ parse tool-call `>= 98%`, không OOM VRAM/RAM, trước khi chạy sweep Q1 khớp ngân sách ($n \in \{1, 3\}$), lát đối chứng embedding `STaRK-PRIME`, đánh giá đầu đọc đóng băng `R15` và xuất đầy đủ báo cáo thống kê Holm–Bonferroni, tỷ lệ nén vết-sang-chứng nhân và bảng hạch toán token/độ trễ.
5. Không có bí mật hay khóa API nào xuất hiện trong mã nguồn, `RetrievalTrace`, cache SQLite hay báo cáo đầu ra, và mọi lượt chạy trên tập test chính thức đều được bảo vệ bằng cờ `--allow-test-eval`.


