<div align="center">

# LLM Long-Term Memory Reliability Evaluation

**《大语言模型长期记忆可靠性评测与非蒸馏数据策略优化》**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Core Deps](https://img.shields.io/badge/core%20deps-stdlib%20only-2E7D32)](#quick-start)
[![Tests](https://img.shields.io/badge/tests-60%20passed-brightgreen)](#quick-start)
[![Zero Distillation](https://img.shields.io/badge/data-100%25%20zero--distillation-8A2BE2)](#experimental-design)
[![License](https://img.shields.io/badge/license-MIT%20(code)%20%7C%20CC--BY--SA--4.0%20(data)-blue)](LICENSE)

<p>
  <a href="#why-this-exists">Why This Exists</a> ·
  <a href="#pipeline-overview">Pipeline</a> ·
  <a href="#experimental-design">Experimental Design</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#local-annotation--blind-re-annotation-workbench">Workbench</a> ·
  <a href="#automated-evaluation--report-engine">Report Engine</a> ·
  <a href="#repository-layout">Layout</a>
</p>

</div>

A **100% zero-distillation**, **matched-pair** evaluation benchmark, local human-annotation workbench, and deterministic analytics toolkit for LLM long-term memory across **Chinese (`ZH`)**, **Japanese (`JA`)**, and **Chinese–Japanese Cross-Lingual (`ZH↔JA`)** multi-session conversations.

---

## Why This Exists

Most long-term memory benchmarks synthesize multi-session dialogues with frontier LLMs and grade them with an LLM judge. That creates three structural blind spots:

1. **Distillation & Compliance Contamination**: Synthetic dialogues introduce *LLMese* distribution shift and upstream licensing ambiguity.
2. **Confounded Capability vs. Noise Failures**: A model failing on a 3,000-token transcript could be failing at *memory reasoning* (attribution, temporal update, abstention) or simply drowning in *conversational haystack noise*.
3. **Non-Deterministic Evaluation**: LLM-as-a-Judge introduces self-preference bias, run-to-run variance, and hidden scoring regressions.

**This repository solves all three** with:
- Strictly **human-grounded, zero-distillation matched pairs** (**Track B** concise minimal pairs vs. **Track A** license-audited open-source human dialogue grafting) to measure context-noise degradation ($\Delta_{\text{noise}} = \text{Acc}_B - \text{Acc}_A$).
- **Deterministic, negation-aware, multi-fact scoring** backed by exact two-sided McNemar tests and fixed-seed paired bootstrap intervals.
- A **zero-dependency local annotation & blind IAA workbench** (`http.server` + single-page UI) and a **one-command HTML / Excel / Markdown / JSON report engine**.

---

## Pipeline Overview

```mermaid
flowchart LR
    B["Track B<br/>Pure Human Minimal Pairs<br/>(500–1k tokens)"] --> WB["Local Workbench<br/>(ltm-eval workbench)<br/>Mirror Validation · Quota · /blind IAA"]
    A["Track A<br/>Audited Open-Source Haystacks<br/>DuLeMon + RealPersonaChat<br/>(1.8k–3.8k tokens)"] --> WB
    WB --> VAL["Strict Shared Validator<br/>Schema · Zero-Distill · Mirror · Gold Self-Test"]
    VAL --> RUN["Controlled Runner<br/>S0 · S1 · S2 · S3<br/>(temp = 0.0, resumable)"]
    RUN --> REP["Report Engine<br/>(ltm-eval report)<br/>Deterministic Scorer · McNemar · Bootstrap"]
    REP --> OUT["Deliverables<br/>HTML/PDF · Multi-Sheet XLSX · MD · JSON"]
```

---

## Six Deliverables Roadmap

| # | Deliverable | Repository Artifacts | Status |
| :-: | :--- | :--- | :--- |
| **1** | **Memory 评测数据集（48 对 / 96 条）** | [`data/exemplars/`](data/exemplars/) · [`schemas/memory_sample.schema.json`](schemas/memory_sample.schema.json) · [`docs/DATA_CARD.md`](docs/DATA_CARD.md) | 2 exemplar pairs (4 items) validated; scaling to 48 pairs via Workbench |
| **2** | **数据标注规范与双盲质检闭环** | [`docs/annotation_guideline_v1.md`](docs/annotation_guideline_v1.md) · [`data/iaa/blind_reannotation_template.csv`](data/iaa/blind_reannotation_template.csv) | v1.0 complete (12 edge-case adjudications + `/blind` IAA & Cohen's κ) |
| **3** | **操作级确定性评测指标体系** | [`docs/metrics_and_prompts.md`](docs/metrics_and_prompts.md) · [`src/ltm_eval/metrics.py`](src/ltm_eval/metrics.py) | Implemented & verified (multi-fact groups, trilingual negation, gold self-check) |
| **4** | **Prompt 优化单变量对照（`S0`–`S3`）** | [`configs/prompt_strategies.yaml`](configs/prompt_strategies.yaml) · [`src/ltm_eval/runner.py`](src/ltm_eval/runner.py) | Implemented with `(model, strategy, sample_id)` checkpoint resume |
| **5** | **自动化评测 CLI 与本地标注工作台** | [`src/ltm_eval/`](src/ltm_eval/) · [`tests/`](tests/) | **60/60 pytest passing** (CLI + Workbench + Blind Mode) |
| **6** | **评测分析与非蒸馏策略研究报告引擎** | [`src/ltm_eval/report.py`](src/ltm_eval/report.py) · [Demo HTML](outputs/demo_report/evaluation_report.html) | Full HTML/SVG/XLSX/MD/JSON engine ready; full 96-item API runs pending |

---

## Experimental Design

### 1. Matched-Pair Data Strategy (`Track A` vs. `Track B`)
Every scenario (`PAIR-001` .. `PAIR-048`) exists as two strictly mirrored, zero-distillation instances verified by the shared mirror validator (ordered probe signatures, remapped ledger records, and remapped required evidence turns):

| Track | Construction Pipeline | Target Length | What It Isolates |
| :--- | :--- | :---: | :--- |
| **Track B** (`human_authored_concise`) | 100% human-written minimal-pair multi-session dialogues | 500–1,000 tokens | Core cognitive, attribution, temporal-update & pragmatic failures |
| **Track A** (`human_corpus_grafted`) | Identical probes grafted into sanitized, license-audited human dialogues (**DuLeMon** `Apache-2.0` + **RealPersonaChat** `CC-BY-SA-4.0`) | 1,800–3,800 tokens | Realistic conversational haystack noise degradation ($\Delta_{\text{noise}}$) |

> **Upstream License Audit**: `nttcslab/japanese-long-term-chat` was audited and proactively excluded due to Section 4(c) non-modification / non-redistribution clauses in its `LICENSE.pdf`. Full compliance provenance is recorded in [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

### 2. Orthogonal 48-Pair (96-Item) Quota Matrix
Defined in [`configs/dataset_quota.yaml`](configs/dataset_quota.yaml) and tracked live inside the Workbench:

| Memory Failure Dimension | `zh_mono` | `jp_to_zh` | `zh_to_jp` | `jp_mono` | Total Pairs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`identity_attribution`** (零代词主语省略 / 第三者误归属) | 5 | 3 | 2 | 2 | **12** |
| **`temporal_conflict`** (跨会话事实更新 / 跨语种状态覆写) | 5 | 2 | 3 | 2 | **12** |
| **`boundary_abstention`** (未提及信息拒答 / 婉拒与假设识别) | 5 | 3 | 2 | 2 | **12** |
| **`cross_session_reasoning`** (多会话联合约束与实体对齐) | 5 | 2 | 3 | 2 | **12** |
| **Total** | **20** | **10** | **10** | **8** | **48 pairs (96 items)** |

### 3. Controlled Prompt Strategies (`S0`–`S3`)
Defined in [`configs/prompt_strategies.yaml`](configs/prompt_strategies.yaml) (all runs enforce `temperature = 0.0`):

| Strategy | Mode | Mechanism |
| :--- | :---: | :--- |
| **`S0_raw_context`** | Single-pass | Baseline: pass full multi-session transcript directly to QA |
| **`S1_naive_summary`** | Two-stage | Free-form prose compression followed by summary-only QA |
| **`S2_structured_ledger`** | Two-stage | 5-tuple JSON memory ledger isolating `entity`, `valid_time`, `source_speaker`, `evidence_turn` |
| **`S3_conflict_crosslingual_gated`** | Two-stage | Conflict-aware governance (`active` / `superseded` / `revoked` / `hypothetical_non_fact`), `ZH↔JA` canonical anchoring, abstention gate & mandatory `[S#-T#]` answer citations |

### 4. Deterministic Scoring & Statistical Rigor
- **Multi-Fact & Trilingual Negation-Aware Scoring**: `gold_answer.required_fact_groups` enforces coverage of every mandatory fact group (while remaining backward-compatible with `acceptable_aliases` for single-fact items). Local negation windows across ZH / JA / EN prevent refuted traps (e.g., `"不是您调去大阪"`) from falsely triggering trap penalties.
- **Gold Self-Consistency Invariant**: `validate` automatically scores every non-abstaining sample's own `gold_answer.primary_answer` against itself and rejects any item that fails to achieve 100% accuracy with zero trap triggers.
- **Paired Inference**: Exact two-sided McNemar $p$-values (unadjusted) and fixed-seed paired bootstrap confidence intervals for both Track B vs. Track A ($\Delta_{\text{noise}}$) and `S1/S2/S3` vs. `S0` within each track.

---

## Quick Start

The core CLI, validator, metrics engine, CSV exporter, and local web workbench run on **Python 3.10+ standard library with zero mandatory third-party dependencies**.

### Installation
```bash
git clone https://github.com/charon13434098-stack/llm-memory-eval.git
cd llm-memory-eval

# Recommended: install into a virtual environment with pytest, PyYAML, and openpyxl
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,export]"

# Optional: add OpenAI-compatible SDK for live API runs via runner.py
pip install -e ".[eval]"
```

*(Without installing extras, you can replace `ltm-eval` below with `PYTHONPATH=src python3 -m ltm_eval.cli`.)*

### Core CLI Commands
```bash
# 1. Run full test suite (60 tests)
pytest -q

# 2. Strict validation (Schema + Zero-Distill + Provenance + Mirror + Gold Self-Check)
ltm-eval validate \
  --track-b data/exemplars/track_b_exemplars.jsonl \
  --track-a data/exemplars/track_a_exemplars.jsonl

# 3. Inspect Track A vs. Track B quota, length, and author-time statistics
ltm-eval stats \
  --track-b data/exemplars/track_b_exemplars.jsonl \
  --track-a data/exemplars/track_a_exemplars.jsonl

# 4. Export human-readable review table (CSV or XLSX)
ltm-eval export-preview \
  --track-b data/exemplars/track_b_exemplars.jsonl \
  --track-a data/exemplars/track_a_exemplars.jsonl \
  --out outputs/exemplars_preview.csv

# 5. Generate offline pipeline verification report (HTML + XLSX + MD + JSON)
ltm-eval report --demo-mock
```

---

## Local Annotation & Blind Re-Annotation Workbench

Launch the zero-dependency local web UI on a working copy so the checked-in exemplars remain untouched:

```bash
mkdir -p outputs/annotation
cp -n data/exemplars/track_{a,b}_exemplars.jsonl outputs/annotation/
cp -n data/iaa/blind_reannotation_template.csv outputs/annotation/

ltm-eval workbench \
  --track-b outputs/annotation/track_b_exemplars.jsonl \
  --track-a outputs/annotation/track_a_exemplars.jsonl \
  --iaa-csv outputs/annotation/blind_reannotation_template.csv \
  --quota configs/dataset_quota.yaml \
  --host 127.0.0.1 --port 8765
```

- **Main Workbench (`http://127.0.0.1:8765/`)**:
  - **Matched-Pair Explorer**: Side-by-side Track B vs. Track A inspection with `is_probe` and `required_evidence_turns` highlighting.
  - **Live Quota & Strict Validation**: Real-time 48-pair progress matrix (`configs/dataset_quota.yaml`) and strict mirror/schema checks before atomic save (with stale-revision `409` protection and two-file rollback reporting).
  - **Track A Grafting Helper**: Paste audited `user:` / `assistant:` open-source turns, automatically remap probe & evidence turn IDs via `grafter.py`, and preview before saving—zero LLM calls involved.
  - **12 Edge-Case Adjudication Drawer**: Dynamically parsed from [`docs/annotation_guideline_v1.md`](docs/annotation_guideline_v1.md) for instant rule lookup.
- **Independent Blind Re-Annotation (`http://127.0.0.1:8765/blind`)**:
  - Pass `--blind-only` to run an isolated session that disables all non-blind admin/IAA routes.
  - Projects only allowlisted query fields (`timestamp`, `language`, `text`), hides gold answers and Round-1 labels, auto-selects the first pending item, and requires explicit confirmation before reopening a completed item.
  - **IAA & Cohen's κ**: Both the workbench IAA tab and `ltm-eval kappa --csv ...` filter to complete pairs, report eligible pair counts and raw agreement, and return `null` when κ is undefined (`pe == 1.0` or zero complete pairs).

---

## Automated Evaluation & Report Engine

### Offline Pipeline Verification Demo
```bash
ltm-eval report --demo-mock
```
Generates watermarked (`MOCK_PIPELINE_VERIFICATION`) verification artifacts in [`outputs/demo_report/`](outputs/demo_report/):
- [`evaluation_report.html`](outputs/demo_report/evaluation_report.html) — Standalone printable report with native SVG charts and interactive failure filters.
- [`evaluation_report.md`](outputs/demo_report/evaluation_report.md) — Publication-ready Markdown summary tables.
- [`evaluation_summary.json`](outputs/demo_report/evaluation_summary.json) — Full structured metrics, CIs, McNemar $p$-values, and item-level attributions.
- `evaluation_report.xlsx` — Multi-sheet styled Excel workbook (generated locally when `openpyxl` is installed; falls back cleanly to UTF-8-SIG CSVs in `evaluation_csv/` otherwise).

### Real Multi-Model Evaluation Runs
```bash
ltm-eval report \
  --track-b data/track_b.jsonl \
  --track-a data/track_a.jsonl \
  --predictions outputs/runs/ \
  --out-dir outputs/evaluation
```

- **Accepted Inputs**: One or more prediction `.jsonl` files, a directory of `.jsonl` files, or a JSON manifest (`{"runs": [{"path": "run.jsonl", "model": "...", "strategy": "S0"}]}`).
- **Data Integrity**: Duplicate `(model, strategy, sample_id)` keys, unknown sample IDs, unknown strategy suffixes, and conflicting manifest metadata are rejected upfront.
- **Separate Citation Accounting**: S3 answer-end `[S#-T#]` citation coverage, ledger evidence coverage, and invalid turn IDs are measured independently and do not distort QA factual accuracy.
- **Quick Single-Run Scoring**: `ltm-eval score --track-b ... --track-a ... --predictions run.jsonl` uses the exact same matched-pair $\Delta_{\text{noise}}$ logic and reports any unknown or unpaired IDs.

---

## Repository Layout

```text
llm-memory-eval/
├── configs/
│   ├── dataset_quota.yaml               # Orthogonal 48-pair (96-item) quota spec
│   └── prompt_strategies.yaml           # Controlled S0–S3 prompt definitions
├── data/
│   ├── exemplars/                       # Validated Track A & Track B human exemplars (JSONL)
│   ├── iaa/                             # Blind re-annotation CSV template for Cohen's κ
│   └── raw_sources/                     # Upstream corpus download & audit notes
├── docs/
│   ├── DATA_CARD.md                     # Upstream license audit & provenance card
│   ├── annotation_guideline_v1.md       # Annotation protocol & 12 edge-case adjudications
│   └── metrics_and_prompts.md           # Operational metric & prompt governance specs
├── schemas/
│   └── memory_sample.schema.json        # Formal JSON Schema with zero-distillation fields
├── src/ltm_eval/
│   ├── cli.py                           # `ltm-eval` CLI entry point
│   ├── schema_validator.py              # Shared strict schema, provenance, mirror & self-test validator
│   ├── grafter.py                       # Track A human-corpus grafting & RealPersonaChat sanitizer
│   ├── metrics.py                       # Deterministic multi-fact/negation scorer, κ & bootstrap
│   ├── runner.py                        # Multi-model S0–S3 API runner with composite-key resume
│   ├── report.py                        # Analytics engine (Δ_noise, McNemar, failure attribution)
│   ├── report_views.py                  # Standalone SVG HTML, XLSX/CSV & Markdown renderers
│   ├── workbench.py / workbench.html    # Zero-dependency local annotation & /blind IAA server
│   └── exporter.py                      # UTF-8-SIG CSV & Excel preview exporter
├── outputs/
│   ├── demo_report/                     # Watermarked pipeline verification artifacts
│   └── exemplars_preview.csv            # Human-readable exemplar preview table
└── tests/                               # 60 unit & integration tests (pytest)
```

---

## References

- **REALTALK**: Lee et al., *REALTALK: A 21-Day Real-World Dataset for Long-Term Conversation* (`arXiv:2502.13270`)
- **TimlMemBench**: *TimlMemBench: A Diagnostic Benchmark for Governed Use of Long-Term Memory in Dialogue Agents* (Findings of EMNLP)
- **HaluMem**: *HaluMem: Evaluating Hallucinations in Memory Systems of Agents* (`arXiv:2511.03506`)
- **LongMemEval**: Wu et al., *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory* (ICLR 2025)
- **DuLeMon**: Xu et al., *Long Time No See! Open-Domain Conversation with Long-Term Persona Memory* (Findings of ACL 2022, `Apache-2.0`)
- **RealPersonaChat**: Yamashita et al., *RealPersonaChat* (Nagoya University, `CC-BY-SA-4.0`)

---

## License

Dual-licensed to honor upstream open-source human dialogue corpora (see [`LICENSE`](LICENSE)):
- **Code, schemas, configs & tests**: [MIT License](LICENSE)
- **Original human-authored data (`Track B`), derived grafted data (`Track A`) & documentation**: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
