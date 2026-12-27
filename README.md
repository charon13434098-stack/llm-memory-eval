<div align="center">

# LLM Long-Term Memory Reliability Evaluation

**《大语言模型长期记忆可靠性评测与非蒸馏数据策略优化》**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Core Deps](https://img.shields.io/badge/core%20deps-stdlib%20only-2E7D32)](#quick-start)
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

## [打开中日双语评测作品 · Offline case study](docs/index.html)

下载或在本机打开 `docs/index.html` 即可交互回放，不需要服务、密钥或模型。GitHub 文件页显示源码。页面内的“原文核对”支持粘贴自有对话，输入仅在当前浏览器标签页处理。

- **跨会话案例**　两对已有样例分别在 S0–S3 下运行，保留 16 条真实回答、提取记录及判分细节。3 条记录在提取或回答时达到输出上限，页面已标注。直接阅读含闲聊的日语对话时，模型误将佐藤的调职归到用户身上。中文案例也暴露了规则对同义表述的漏判。样例的人工来源及独立复标尚未证实，仅供诊断。
- **说话人归属**　从 DuLeMon 和 RealPersonaChat 各抽取 64 段对话，每种语言均分到探索组和验证组。每段交换 A/B 标签后再次提问。探索组 64 段中有 34 段两次都答对，26 段只答对一次，4 段两次都错。26 段未改变选择的回答均为 B。每段按一对统计。这项逐字匹配测试独立于人工跨会话配额。
- **复核规则验证**　只在交换标签后答案随之翻转时采用首答。新抽取的 64 段对话中，直接采用全部首答会答对 46 段。每段增加一次调用后，自动采用了 40 段，答对 37 段，保留项正确率为 92.5%，覆盖率为 62.5%。另 24 段须复核，未计入正确率。这些数字仅描述本次模型与提示下的说话人测试。
- **复核方法**　运行 `python3 scripts/memory_study.py verify`，以仓库里的评分器重新计算页面内的结果。脚本不依赖云服务，原始输出嵌在页面中。旧版 `--demo-mock` 仅用于测试报告生成器。

<details>
<summary>复现实验 · Apple Silicon / Python 3.12</summary>

在仓库根目录执行。仅复核归档分数时，使用上面的 verify 命令即可。完整复跑需单独下载模型与源语料。下例在临时目录运行，避免覆盖归档结果。

```bash
D="$(mktemp -d)"
curl -fLsS https://dialogue.bj.bcebos.com/Knover/DuLeMon.zip -o "$D/source.zip"
curl -fLsS https://github.com/nu-dialogue/real-persona-chat/archive/refs/tags/v1.0.0.zip -o "$D/ja.zip"
python3 scripts/memory_study.py verify --folder "$D"
uv venv --python 3.12 "$D/.venv"
uv pip install --python "$D/.venv/bin/python" mlx-lm==0.32.2 mlx==0.33.0 transformers==5.27.1 tokenizers==0.23.3 pyyaml==6.0.5 numpy==2.5.5
"$D/.venv/bin/hf" download mlx-community/Qwen3-1.7B-4bit --revision 3b1b1768f8f8cf8351c712464f906e86c2b8269e --local-dir "$D/model"
HF_HUB_OFFLINE=1 "$D/.venv/bin/python" scripts/memory_study.py run --folder "$D"
python3 scripts/memory_study.py build --folder "$D" --page "$D/index.html"
python3 scripts/memory_study.py verify --folder "$D" --page "$D/index.html"
```

`verify --folder` 会校验两份语料压缩包的 SHA-256，并重建对话、引文、源标签和提示指纹。不同平台或依赖版本可能改变生成结果。归档页面是本次实测快照，复算分数本身不能证明模型输出的来源。数据集声明是正式采集要求，自动检查只能验证字段和引用的一致性。

</details>

## Why This Exists

How can we tell a memory extraction failure from an answer error or a scoring error? This toolkit keeps the transcript, extracted memory, generated answer and deterministic checks separate. For the planned human-authored benchmark, each scenario has a concise version and a second version with conversational background. The local annotation workbench supports paired editing and blind re-annotation.

## Pipeline Overview

```mermaid
flowchart LR
    B["Track B<br/>Pure Human Minimal Pairs<br/>(500–1k tokens)"] --> WB["Local Workbench<br/>(ltm-eval workbench)<br/>Mirror Validation · Quota · /blind IAA"]
    A["Track A<br/>Background conversations<br/>DuLeMon + RealPersonaChat<br/>(1.8k–3.8k tokens)"] --> WB
    WB --> VAL["Strict Shared Validator<br/>Schema · Zero-Distill · Mirror · Gold Self-Test"]
    VAL --> RUN["Controlled Runner<br/>S0 · S1 · S2 · S3<br/>(temp = 0.0, resumable)"]
    RUN --> REP["Report Engine<br/>(ltm-eval report)<br/>Deterministic Scorer · McNemar · Bootstrap"]
    REP --> OUT["Deliverables<br/>HTML/PDF · Multi-Sheet XLSX · MD · JSON"]
```

---

## Six Deliverables Roadmap

| # | Deliverable | Repository Artifacts | Status |
| :-: | :--- | :--- | :--- |
| **1** | **Memory 评测数据集（48 对 / 96 条）** | [`data/exemplars/`](data/exemplars/) · [`schemas/memory_sample.schema.json`](schemas/memory_sample.schema.json) · [`docs/DATA_CARD.md`](docs/DATA_CARD.md) | 2 example pairs pass schema checks. Formal collection and independent review pending |
| **2** | **数据标注规范与双盲质检闭环** | [`docs/annotation_guideline_v1.md`](docs/annotation_guideline_v1.md) · [`data/iaa/blind_reannotation_template.csv`](data/iaa/blind_reannotation_template.csv) | v1.0 complete (12 edge-case adjudications + `/blind` IAA & Cohen's κ) |
| **3** | **操作级确定性评测指标体系** | [`docs/metrics_and_prompts.md`](docs/metrics_and_prompts.md) · [`src/ltm_eval/metrics.py`](src/ltm_eval/metrics.py) | Implemented & verified (multi-fact groups, trilingual negation, gold self-check) |
| **4** | **Prompt 策略对照（`S0`–`S3`）** | [`configs/prompt_strategies.yaml`](configs/prompt_strategies.yaml) · [`src/ltm_eval/runner.py`](src/ltm_eval/runner.py) | Implemented with `(model, strategy, sample_id)` checkpoint resume |
| **5** | **自动化评测 CLI 与本地标注工作台** | [`src/ltm_eval/`](src/ltm_eval/) · [`tests/`](tests/) | Regression tests for CLI, Workbench, blind mode and the offline study |
| **6** | **评测分析与非蒸馏策略研究报告引擎** | [`src/ltm_eval/report.py`](src/ltm_eval/report.py) · [Demo HTML](outputs/demo_report/evaluation_report.html) | Full HTML/SVG/XLSX/MD/JSON engine ready; full 96-item API runs pending |

---

## Experimental Design

### 1. Matched-Pair Data Strategy (`Track A` vs. `Track B`)
The planned 48 scenarios each require two matched versions checked by the shared mirror validator (ordered probe signatures, remapped ledger records, and remapped required evidence turns):

| Track | Construction Pipeline | Target Length | What It Isolates |
| :--- | :--- | :---: | :--- |
| **Track B** (`human_authored_concise`) | Human-written multi-session dialogues required for the formal set | 500–1,000 tokens | Core cognitive, attribution, temporal-update & pragmatic failures |
| **Track A** (`human_corpus_grafted`) | Identical probes grafted into selected background dialogues (DuLeMon + RealPersonaChat, see [source scope](docs/DATA_CARD.md)) | 1,800–3,800 tokens | Realistic conversational haystack noise degradation ($\Delta_{\text{noise}}$) |

> **Upstream sources**: `nttcslab/japanese-long-term-chat` was audited and proactively excluded due to Section 4(c) non-modification / non-redistribution clauses in its `LICENSE.pdf`. Scope and licensing uncertainties are recorded in [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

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
# 1. Run full test suite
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
- **DuLeMon**: Xu et al., *Long Time No See! Open-Domain Conversation with Long-Term Persona Memory* (Findings of ACL 2022, [source and scope](docs/DATA_CARD.md))
- **RealPersonaChat**: Yamashita et al., *RealPersonaChat* (Nagoya University, `CC-BY-SA-4.0`)

---

## License

See [`LICENSE`](LICENSE) for project terms and the [data card](docs/DATA_CARD.md) for third-party materials. The external DuLeMon archive did not contain a separate license file.
- **Code, schemas, configs & tests**: [MIT License](LICENSE)
- **Original data (`Track B`), derived grafted data (`Track A`) & documentation**: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
