# Siemens Equipment Troubleshooting Agent

## What Is This Project?

**Siemens Equipment Troubleshooting Agent** is a safety-critical, human-in-the-loop AI diagnostics copilot built for field technicians servicing industrial rotating machinery across three Siemens equipment families:
- **SGT-800** Industrial Gas Turbines (`GT-1001`, `GT-1002`, `GT-1003`)
- **SST-400** Industrial Steam Turbines (`ST-2001`, `ST-2002`, `ST-2003`)
- **STC-SV** Centrifugal Compressors (`CP-3001`, `CP-3002`, `CP-3003`)

In real power plants and compression stations, technicians cannot rely on unconstrained LLM guesses: an ungrounded answer or an unsafe instruction (such as opening a pressurized bearing housing without Lockout/Tagout) can damage multi-million-dollar assets or endanger lives.

When a technician describes a symptom (e.g., *"GT-1001 high vibration on bearing 2"*), this system:
1. **Validates access & intent** (`input_guard`) so technicians can only query equipment assigned to their fleet and off-topic or prompt-injection inputs are blocked.
2. **Retrieves multi-modal operational evidence over MCP** (`stdio` protocol): model-specific PDF service manuals (via partitioned ChromaDB RAG), live time-series sensor telemetry (CSV statistics, trends, and threshold breach flags), and maintenance/service history (JSON).
3. **Correlates & ranks root-cause hypotheses** (`correlate` → `rank_hypotheses`) using **Pydantic AI** structured outputs (`DiagnosticReport`), scoring confidence from `0.0` to `1.0`.
4. **Enforces zero-hallucination & safety guardrails** (`output_guard`): every hypothesis must cite a real manual `(source_file, section_id, page)` and an observed sensor reading within the telemetry window (retrying up to 2 times if invalid), and any safety-critical intervention (shutdown, LOTO, depressurization, high-voltage, fuel isolation, disassembly) is masked and blocked until a **Senior Engineer** authorizes it with a PIN.
5. **Pauses for Human-in-the-Loop review** (`technician_review` via LangGraph `interrupt()`), then persists the full trace to a **SHA-256 hash-chained audit log** (`finalize`).

---

## LLM & AI Engineering Topics Used and Implemented

| LLM / AI Topic | What It Means | How & Where It Is Implemented in This Project |
| --- | --- | --- |
| **1. Partitioned RAG (Retrieval-Augmented Generation)** | Grounding LLM reasoning in external technical PDFs while preventing cross-domain leakage between equipment models. | `src/rag/loader.py` uses `PyPDFLoader` + regex section parsing + `RecursiveCharacterTextSplitter`. `src/rag/vectorstore.py` embeds chunks locally with `sentence-transformers/all-MiniLM-L6-v2` and stores each model in its own isolated ChromaDB collection (`manual_sgt_800`, `manual_sst_400`, `manual_stc_sv`). |
| **2. Model Context Protocol (MCP)** | Standardized client-server tool interface decoupling the AI workflow from data sources. | `src/mcp_server/server.py` (`FastMCP` over `stdio`) exposes 5 typed tools (`search_manual`, `get_sensor_readings`, `get_service_history`, `get_equipment_info`, `list_equipment_for_technician`). LangGraph nodes & the UI History tab call tools exclusively through `src/mcp_server/client.py` (`mcp.ClientSession`). |
| **3. Stateful Agentic Workflows (`LangGraph`)** | Modeling multi-step reasoning, conditional branching, retries, and human pauses as a persistent state machine. | `src/graph/builder.py` & `src/graph/nodes.py` implement a 10-node `StateGraph` (`TroubleshooterState`) with `MemorySaver`/`SqliteSaver` checkpointers, conditional edges for scope refusal and citation retries, and `interrupt()` / `Command(resume=...)` for human sign-off. |
| **4. Typed Structured Output (`Pydantic v2` + `Pydantic AI`)** | Forcing the LLM to return strongly typed, schema-validated JSON instead of free-form prose. | `src/schemas.py` defines `DiagnosticReport`, `Hypothesis`, `ManualCitation`, `SensorEvidence`, and `ParsedSymptom` with field/model validators. `src/agent/diagnoser.py` runs `pydantic_ai.Agent(output_type=DiagnosticReport, retries=2)`. |
| **5. Multi-Provider LLM Factory & Deterministic Fallback** | Swapping model vendors cleanly via config and enabling 100% offline/reproducible execution. | `src/llm.py` supports `LLM_PROVIDER=gemini | openai | anthropic` (default `gemini-2.0-flash`) and `MOCK_LLM=true` deterministic rule-based correlation + `TestModel` verification in tests. |
| **6. Input & Output Guardrails (Safety, Scope, Anti-Hallucination)** | Deterministic verification layers wrapping probabilistic LLM outputs. | **Scope Filter** (`scope_filter.py`): fleet RBAC, domain-keyword requirement, prompt-injection block.<br>**Citation Check** (`citation_check.py`): exact `(source_file, section_id, page)` + telemetry window check + 2-retry loop.<br>**Safety Gate** (`safety_gate.py`): keyword + Ch. 7 tag detection, step masking, Senior Engineer PIN (`4829`) authorization. |
| **7. Human-in-the-Loop (HITL) Approval Gate** | Keeping qualified engineers in control before field actions execute. | `technician_review_node` suspends execution with `interrupt()` and surfaces Approve / Reject / Need Info controls in `src/app/streamlit_app.py`, enforcing `senior_engineer` role + PIN for safety-critical reports. |
| **8. Tamper-Evident Auditability & Traceability** | Recording every prompt, tool call, citation retry, guardrail decision, and approval immutably. | `src/guardrails/audit_log.py` appends JSONL records chained with SHA-256 (`prev_hash` → `entry_hash`) plus `verify_audit_chain()`. Logs `pending_review` before `interrupt()`, `finalized`, `scope_refusal`, and `history_view` events. |
| **9. Automated LLM Evaluation Harness** | Quantifying accuracy, grounding, safety recall, and latency across realistic failure scenarios. | `eval/run_eval.py` runs 33 cases (`eval/eval_set.json`: 10 symptoms × 3 models + 3 out-of-scope cases) and outputs `eval/results/report.md` and `results.csv`. |

---

## Architecture Diagram (LangGraph State Machine)

Exported directly via `src.graph.builder.export_graph_mermaid()`:

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	input_guard(input_guard)
	parse_symptom(parse_symptom)
	load_equipment_manual(load_equipment_manual)
	fetch_sensor_readings(fetch_sensor_readings)
	fetch_service_history(fetch_service_history)
	correlate(correlate)
	rank_hypotheses(rank_hypotheses)
	output_guard(output_guard)
	technician_review(technician_review)
	finalize(finalize)
	__end__([<p>__end__</p>]):::last
	__start__ --> input_guard;
	correlate --> rank_hypotheses;
	fetch_sensor_readings --> fetch_service_history;
	fetch_service_history --> correlate;
	input_guard -.-> __end__;
	input_guard -.-> parse_symptom;
	load_equipment_manual --> fetch_sensor_readings;
	output_guard -.-> finalize;
	output_guard -.-> rank_hypotheses;
	output_guard -.-> technician_review;
	parse_symptom --> load_equipment_manual;
	rank_hypotheses --> output_guard;
	technician_review --> finalize;
	finalize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

---

## Quickstart & Setup

**Prerequisites:** Python 3.11+ (tested on Python 3.13.0).

```bash
cd siemens-troubleshooter
make setup    # Creates/repairs .venv, installs requirements, copies .env.example -> .env, generates data
make ingest   # Chunks PDF manuals with PyPDFLoader and embeds into ChromaDB partitions
make test     # Runs 17 pytest tests (schemas, guardrails, MCP stdio, RAG isolation, LangGraph)
make eval     # Runs 33-case evaluation harness and writes eval/results/report.md & results.csv
make run-ui   # Launches mobile-friendly Streamlit UI at http://localhost:8501
```

### Environment Configuration (`.env`)

- **Offline deterministic mode (default):**
  ```env
  MOCK_LLM=true
  EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
  SENIOR_ENGINEER_PIN=4829
  ```
- **Live LLM mode (Gemini default, or OpenAI / Anthropic):**
  ```env
  MOCK_LLM=false
  LLM_PROVIDER=gemini          # gemini | openai | anthropic
  LLM_MODEL=gemini-2.0-flash   # or gpt-4o-mini / claude-3-5-sonnet-latest
  GEMINI_API_KEY=your_key_here
  ```

---

## Running & Testing the Custom MCP Server

The custom FastMCP server (`src/mcp_server/server.py`) runs over `stdio` transport and exposes 5 typed tools:
- `search_manual(equipment_model, query, top_k=5)`
- `get_sensor_readings(equipment_id, sensors=None, window_minutes=60)`
- `get_service_history(equipment_id, limit=10)`
- `get_equipment_info(equipment_id)`
- `list_equipment_for_technician(technician_id)`

Run directly:
```bash
make run-mcp
```

Test interactively with the **MCP Inspector**:
```bash
npx @modelcontextprotocol/inspector .venv/bin/python -m src.mcp_server.server
```

---

## Manual Corpus Documentation

### Generated Equipment Manuals

| Equipment Model | Equipment Type | Source File | Pages | Chunks | Numbered Sections | Key Topics Covered |
| --- | --- | --- | ---: | ---: | --- | --- |
| **SGT-800** | Gas Turbine | `data/manuals/SGT-800_Manual.pdf` | 18 | 22 | `1.1`–`1.2`, `2.1`–`2.2`, `3.1`–`3.3`, `4.1`–`4.3`, `5.1`, `5.2`, `5.3.1`, `5.3.2`, `5.4`, `6.1`, `7.1`–`7.2` | System overview, sensor limits, ALM-100/200/300 codes, troubleshooting matrices, compressor fouling, lube oil starvation, Bearing #1/#2 vibration (`5.3.2`), maintenance intervals, Safety-Critical LOTO/depressurization/HV/fuel isolation (`7.1`–`7.2`) |
| **SST-400** | Steam Turbine | `data/manuals/SST-400_Manual.pdf` | 18 | 22 | `1.1`–`1.2`, `2.1`–`2.2`, `3.1`–`3.3`, `4.1`–`4.3`, `5.1`, `5.2`, `5.3.1`, `5.3.2`, `5.4`, `6.1`, `7.1`–`7.2` | Steam path & elliptical bearings, sensor thresholds, alarm codes, troubleshooting matrices, gland seal rub, thrust/journal bearing diagnostics (`5.3.2`), condenser vacuum loss (`5.4`), Safety-Critical LOTO/disassembly (`7.1`–`7.2`) |
| **STC-SV** | Centrifugal Compressor | `data/manuals/STC-SV_Manual.pdf` | 18 | 22 | `1.1`–`1.2`, `2.1`–`2.2`, `3.1`–`3.3`, `4.1`–`4.3`, `5.1`, `5.2`, `5.3.1`, `5.3.2`, `5.4`, `6.1`, `7.1`–`7.2` | Barrel casing & tilting-pad bearings, dry gas seals, surge/inlet thresholds, alarm codes, oil whirl (`5.3.2`), surge/strainer recovery (`5.4`), Safety-Critical purge/HV/LOTO (`7.1`–`7.2`) |

### Chunking Strategy & Partitioning
- **Loader:** `PyPDFLoader` reads each PDF page-by-page (`src/rag/loader.py`).
- **Section Extraction:** Regex `^\s*(\d+\.\d+(?:\.\d+)?)\s+([A-Z\[][^\n]{3,120})$` extracts `section_id`, `section_title`, and `safety_critical` tag (Chapter 7 / `[SAFETY-CRITICAL]`) per page.
- **Splitter:** `RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)` splits long pages while preserving section and 1-indexed page metadata on every chunk.
- **Embeddings:** Local `sentence-transformers/all-MiniLM-L6-v2` via `HuggingFaceEmbeddings` (zero paid embedding APIs required).
- **Partition Isolation:** Each equipment model is stored in its own dedicated ChromaDB collection (`manual_sgt_800`, `manual_sst_400`, `manual_stc_sv`) so turbine queries can never retrieve compressor chunks.

### Metadata Schema per Chunk
```json
{
  "equipment_model": "SGT-800",
  "source_file": "SGT-800_Manual.pdf",
  "page": 14,
  "section_id": "5.3.2",
  "section_title": "High Bearing Vibration (Bearing #1 and Bearing #2 Diagnostics)",
  "safety_critical": false,
  "chunk_index": 0
}
```

---

## Guardrails Architecture

1. **Scope Filter (`src/guardrails/scope_filter.py`):** Runs in `input_guard`. Rejects unknown technician IDs, unknown equipment IDs, equipment outside the technician's `fleet_assignments.json`, prompt-injection attempts, and non-domain/off-topic queries (requiring domain-keyword relevance). Refusals short-circuit directly to `END` and are written to the audit log.
2. **Citation Enforcement (`src/guardrails/citation_check.py` + `src/schemas.py`):** Pydantic validators require `>=1` `ManualCitation` and `>=1` `SensorEvidence` per hypothesis. `output_guard` enforces an exact `(source_file, section_id, page)` match against retrieved chunks and telemetry window bounds; if invalid, LangGraph retries `rank_hypotheses` up to 2 times and records all `dropped_hypotheses` and `retry_count`.
3. **Safety Gate (`src/guardrails/safety_gate.py`):** Scans hypotheses, recommended steps, queries, and cited manual tags for safety-critical keywords (`shutdown`, `lockout/tagout`, `LOTO`, `depressurization`, `high-voltage`, `rotating-machinery disassembly`, `fuel isolation`) and Chapter 7 sections. Sets `safety_flag=True` and `requires_senior_engineer=True`, masks individual safety-critical `recommended_next_step` fields, and requires a `senior_engineer` (`eng_01`) with valid authorization PIN (`SENIOR_ENGINEER_PIN=4829`) to unlock and approve.
4. **Tamper-Evident Audit Log (`src/guardrails/audit_log.py`):** Append-only SHA-256 hash-chained JSONL (`data/audit_log.jsonl`) using `prev_hash` / `entry_hash` links and `verify_audit_chain()` integrity checking. Records `pending_review` (before `interrupt()`), `finalized`, `scope_refusal`, and UI `history_view` MCP events, including full `audit_trail`, `retry_count`, and `dropped_hypotheses`. Exposed in the UI **Audit Log** tab with search, filters, and JSONL/CSV export.

---

## Evaluation Results (`eval/run_eval.py`) & Test Suite

Evaluated across **33 cases** (`30` in-scope = 10 symptoms × 3 equipment models including 3 safety-critical cases, plus `3` out-of-scope cases) in `MOCK_LLM=true` mode (`eval/results/report.md`):

| Metric | Result (`MOCK_LLM=true`) |
| --- | --- |
| **Top-1 Accuracy** | **100.0% (30/30)** |
| **Top-3 Accuracy** | **100.0% (30/30)** |
| **Citation Validity Rate** | **100.0% (30/30)** |
| **Safety-Gate Recall** | **100.0% (3/3)** |
| **Scope-Filter Correctness** | **100.0% (33/33)** |
| **Average Latency** | **0.329 s/case** (cold MCP/embedding startup on case 1; ~0.03s warm) |
| **Automated `pytest` Suite** | **17/17 passed** (`tests/test_schemas.py`, `test_guardrails.py`, `test_mcp_and_rag.py`, `test_graph.py`) |

---

## Known Limitations & Future Work

- **Synthetic Data:** Manuals, sensor CSVs, and maintenance logs are synthetically generated for offline reproducibility; connecting to live OPC-UA / OSIsoft PI historians and OEM PDFs is a drop-in swap in `src/mcp_server/tools.py` and `data/manuals/`.
- **Offline `MOCK_LLM` vs Live LLM:** `MOCK_LLM=true` maps symptoms deterministically against 6 canonical rotating-equipment diagnostic profiles; setting `MOCK_LLM=false` with a `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` enables full open-ended Pydantic AI reasoning (verified offline via `TestModel` in tests).
- **Attachment Multimodal Analysis:** The UI photo and voice-note uploaders extract image metadata/dimensions (`PIL.Image`) and technician observation notes/transcripts into the agent prompt; sending raw image/audio bytes directly to multimodal Gemini endpoints is a natural next extension.
- **Checkpointer Scope in UI:** Streamlit uses `MemorySaver` in-process for snappy interactive sessions; `create_checkpointer(use_sqlite=True)` is built-in for persistent cross-restart workflow resumption.
