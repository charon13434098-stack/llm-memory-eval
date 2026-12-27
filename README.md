# LLM Long-Term Memory Reliability Evaluation & Non-Distilled Data Strategy

**《大语言模型长期记忆可靠性评测与数据策略优化》**

A **zero-distillation**, **matched-pair** evaluation benchmark and data-strategy study for LLM long-term memory across **Chinese (`ZH`)**, **Japanese (`JA`)**, and **Chinese–Japanese Cross-Lingual (`ZH↔JA`)** multi-session conversations.

> **Core Position**: Most existing long-term memory benchmarks synthesize dialogues with frontier LLMs and score them with an LLM judge—introducing *LLMese* distribution shift, self-preference bias, and upstream data-compliance ambiguity. This project adopts a **100% zero-distillation, human-grounded** methodology and directly compares two compliant data-construction pipelines (**Track A: Open-Source Human Corpus Grafting** vs. **Track B: Pure Handcrafted Minimal Pairs**) to decouple capability failures from context-noise degradation.

---

## Six Deliverables Roadmap

| # | Deliverable | Repository Artifact | Status |
| :-: | :--- | :--- | :--- |
| **1** | **Memory 评测数据集（48 对 / 96 条）** | [`data/exemplars/`](data/exemplars/) · [`schemas/memory_sample.schema.json`](schemas/memory_sample.schema.json) · [`docs/DATA_CARD.md`](docs/DATA_CARD.md) | Exemplars (2 pairs / 4 items) validated; scaling to 48 pairs |
| **2** | **数据标注规范与质检闭环** | [`docs/annotation_guideline_v1.md`](docs/annotation_guideline_v1.md) · [`data/iaa/blind_reannotation_template.csv`](data/iaa/blind_reannotation_template.csv) | v1.0 drafted (with 12 edge-case adjudications & Kappa protocol) |
| **3** | **操作级评测指标体系** | [`docs/metrics_and_prompts.md`](docs/metrics_and_prompts.md) · [`src/ltm_eval/metrics.py`](src/ltm_eval/metrics.py) | Implemented & unit-tested |
| **4** | **Prompt 优化对照实验（`S0`–`S3`）** | [`configs/prompt_strategies.yaml`](configs/prompt_strategies.yaml) · [`src/ltm_eval/runner.py`](src/ltm_eval/runner.py) | Runner & strategy configs ready for multi-model API runs |
| **5** | **Python 自动化评测工具** | [`src/ltm_eval/`](src/ltm_eval/) · [`tests/`](tests/) | CLI and local annotation workbench implemented |
| **6** | **模型评测与非蒸馏数据策略研究报告** | [`report`](src/ltm_eval/report.py) · [demo](outputs/demo_report/evaluation_report.html) | Report engine implemented. Full dataset and real runs pending |

---

## Experimental Design at a Glance

### 1. Matched-Pair Zero-Distillation Comparison (`Track A` vs. `Track B`)
Every core memory scenario (`PAIR-001` .. `PAIR-048`) is evaluated under two strictly paired, zero-distillation data pipelines:
- **Track B (`human_authored_concise`)**: 100% human-written minimal-pair multi-session dialogues (~500–1,000 tokens). Isolates **core cognitive, attribution, temporal, and pragmatic failures**.
- **Track A (`human_corpus_grafted`)**: Identical probes grafted into sanitized, license-audited open-source human dialogues—**DuLeMon** (`Apache-2.0`, Chinese) and **RealPersonaChat** (`CC-BY-SA-4.0`, Japanese) (~1,800–3,800 tokens). Measures **realistic conversational noise degradation**.

*(Compliance Note: `nttcslab/japanese-long-term-chat` was audited during source selection and proactively excluded due to Section 4(c) non-modification / non-redistribution restrictions in its `LICENSE.pdf`; see [`docs/DATA_CARD.md`](docs/DATA_CARD.md).)*

### 2. Orthogonal 48-Pair (96-Item) Coverage + ZH↔JA Differentiator
- **4 Memory Failure Dimensions** (12 pairs each): `identity_attribution`, `temporal_conflict`, `boundary_abstention`, `cross_session_reasoning`.
- **3 Language Tracks**: `zh_mono` (20 pairs) · `zh_jp_cross` (`jp_to_zh` 10 + `zh_to_jp` 10 = 20 pairs) · `jp_mono` control baseline (8 pairs).
- **ZH↔JA Linguistic Stress Tests**: Japanese zero-anaphora (`主語省略`), indirect pragmatic refusals (`〜はちょっと…`, `結構です`), false friends & katakana entity alignment, and cross-lingual fact superseding.

---

## Quick Start

The core validator, metrics engine, and CSV exporter run on **Python 3.10+ standard library with zero mandatory third-party dependencies**.

```bash
# 1. Validate exemplar dataset (Schema + Zero-Distillation Guards + Track A/B Mirror Invariants)
PYTHONPATH=src python3 -m ltm_eval.cli validate \
  --track-b data/exemplars/track_b_exemplars.jsonl \
  --track-a data/exemplars/track_a_exemplars.jsonl

# 2. Inspect dataset distribution & Track A vs Track B length/ROI stats
PYTHONPATH=src python3 -m ltm_eval.cli stats \
  --track-b data/exemplars/track_b_exemplars.jsonl \
  --track-a data/exemplars/track_a_exemplars.jsonl

# 3. Export human-readable review spreadsheet (CSV / Excel)
PYTHONPATH=src python3 -m ltm_eval.cli export-preview \
  --track-b data/exemplars/track_b_exemplars.jsonl \
  --track-a data/exemplars/track_a_exemplars.jsonl \
  --out outputs/exemplars_preview.csv

# 4. Run unit test suite
python3 -m pytest -q
```

---

## Local human annotation

Run from the repository root. Both commands work with the standard library. To install the console entry point, pytest, PyYAML and Excel support, run `python3 -m pip install -e '.[dev,export]'` in a virtual environment. Replace `PYTHONPATH=src python3 -m ltm_eval.cli` below with `ltm-eval` after installation.

Use working copies for editing. These setup commands leave existing work intact.

```bash
mkdir -p outputs/annotation
cp -n data/exemplars/track_{a,b}_exemplars.jsonl outputs/annotation/
cp -n data/iaa/blind_reannotation_template.csv outputs/annotation/
PYTHONPATH=src python3 -m ltm_eval.cli workbench \
  --track-b outputs/annotation/track_b_exemplars.jsonl \
  --track-a outputs/annotation/track_a_exemplars.jsonl \
  --iaa-csv outputs/annotation/blind_reannotation_template.csv \
  --quota configs/dataset_quota.yaml --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/` to compare probes, required evidence, provenance and quota counts. The editor validates both sides before saving. To save one side during construction, explicitly enable the pending mirror checkbox. Validation stays strict by default. Run `validate` on the completed files before evaluation. The workbench detects stale saves and replaces each file atomically. A two-file save attempts rollback on failure, with no crash-atomic guarantee across files.

For grafting, select a Track B sample and paste audited human turns, one per line prefixed with `user:` or `assistant:`. Supply the dates, upstream dialogue IDs, sanitization notes, author and minutes. Inspect the preview and remapped evidence before saving. Review factual conflicts manually using the guideline drawer. No model calls are made.

For independent review, prepare CSV rows for the selected sample IDs using the template headers. Replace the placeholder labels and leave the second labels blank. Open `http://127.0.0.1:8765/blind` directly after the prescribed interval. Start the workbench with `--blind-only` for a separate session that disables all non-blind API routes. The blind view receives the query, transcript, IDs and completion state. It opens the first pending task and requires confirmation to replace completed labels. Keep the server local. The IAA view and `kappa` command report the number of complete pairs and raw agreement per field. They return `null` for κ when there are no complete pairs or expected agreement equals one.

## Evaluation reports

```bash
# Offline pipeline check using only the supplied human exemplars
PYTHONPATH=src python3 -m ltm_eval.cli report --demo-mock

# Real predictions from the runner, using the corresponding track files
PYTHONPATH=src python3 -m ltm_eval.cli report \
  --track-b data/exemplars/track_b_exemplars.jsonl \
  --track-a data/exemplars/track_a_exemplars.jsonl \
  --predictions outputs/runs/ --out-dir outputs/evaluation
```

The demo writes only to [outputs/demo_report/](outputs/demo_report/). Every demo output bears **MOCK_PIPELINE_VERIFICATION**. Its synthetic predictions exercise the pipeline and provide no evidence about model quality.

For real runs, supply one or more JSONL files, directories of JSONLs or JSON manifests. Each row needs `sample_id`, `model`, `strategy` (S0–S3 or the configured long name) and a string `prediction`. A manifest such as `{"runs":[{"path":"run.jsonl","model":"model-name","strategy":"S0"}]}` can supply missing run metadata. Paths resolve relative to the manifest. Duplicate model/strategy/sample keys, unknown IDs and conflicting metadata are rejected.

For multi-fact questions, put alternative phrases for each required fact in one inner array of `gold_answer.required_fact_groups`. Each group must match. Omitting the field retains single-fact `acceptable_aliases` scoring. Validation checks each non-abstaining primary answer against the scorer. Local negation rules filter refuted traps but cannot resolve arbitrary scope or paraphrases.

`score` accepts bare prediction rows as a single run. It reports unknown sample IDs and lists unpaired predictions per run. Reports reject unknown IDs. S3 answer citation coverage uses bracketed turn IDs at the end of the answer. Ledger evidence coverage is measured independently. Both use the fraction of required IDs found per item. Unknown turn IDs are listed separately.

Reports include standalone printable `evaluation_report.html`, `evaluation_summary.json`, `evaluation_report.md` and `evaluation_report.xlsx` (or UTF-8 CSV tables in `evaluation_csv/` without openpyxl). Noise Δ uses B minus A on complete pairs per run. Prompt effects compare shared sample IDs against S0 separately by track. Intervals use a fixed-seed paired bootstrap. Exact two-sided McNemar p-values are unadjusted. Failure labels may overlap. Missing evidence is a separate citation check and does not change QA accuracy.

Run the full suite with `python3 -m pytest -q`.

## References
- **REALTALK**: Lee et al., *REALTALK: A 21-Day Real-World Dataset for Long-Term Conversation* (`arXiv:2502.13270`)
- **TimlMemBench**: *TimlMemBench: A Diagnostic Benchmark for Governed Use of Long-Term Memory in Dialogue Agents* (Findings of EMNLP)
- **HaluMem**: *HaluMem: Evaluating Hallucinations in Memory Systems of Agents* (`arXiv:2511.03506`)
- **LongMemEval**: Wu et al., *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory* (ICLR 2025)
- **DuLeMon**: Xu et al., *Long Time No See! Open-Domain Conversation with Long-Term Persona Memory* (Findings of ACL 2022, `Apache-2.0`)
- **RealPersonaChat**: Yamashita et al., *RealPersonaChat* (Nagoya University, `CC-BY-SA-4.0`)
