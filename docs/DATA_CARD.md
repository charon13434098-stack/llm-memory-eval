# Data Card & Zero-Distillation Compliance Audit

**Dataset Name**: Zero-Distill Matched-Pair LTM Benchmark (`ZH` / `JA` / `ZH↔JA`)  
**Target Scale**: 48 Matched Pairs = **96 Evaluation Items** (48 Track B + 48 Track A)  
**Version**: v0.1 (Schema + Exemplar Release)  
**Data License**: `CC-BY-SA-4.0` (compatible with upstream `RealPersonaChat` `CC-BY-SA-4.0` and `DuLeMon` `Apache-2.0`)

---

## 1. Zero-Distillation Methodology Statement（零蒸馏声明）

To prevent synthetic distribution collapse, circular LLM-evaluating-LLM bias, and upstream Terms-of-Service risks, this dataset enforces three hard provenance invariants (checked automatically by `src/ltm_eval/schema_validator.py`):

1. **`distillation_free: true`**: Zero outputs from frontier LLMs (GPT-4/o, Claude, Gemini, etc.) are used as dialogue turns, memory gold labels, or ground-truth answers.
2. **`llm_generated_dialogue: false`**: All dialogue turns originate either from **100% human-authored minimal-pair scripts** (Track B) or **human-collected open-source dialogue corpora + human-authored memory probes** (Track A).
3. **Human-Grounded Adjudication & Deterministic Scoring**: Primary evaluation relies on explicit structured memory ledgers (`gold_memory_ledger`) and trap taxonomies (`forbidden_errors`) rather than uncalibrated LLM-as-a-Judge scores.

---

## 2. Upstream Open-Source Corpus Compliance Audit（上游语料合规审计记录）

Before constructing **Track A** (open-source human dialogue haystack grafting), candidate human dialogue corpora were audited at the license-text level:

| Candidate Corpus | Language | Data Origin | Audited License | Audit Decision | Rationale & Handling |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DuLeMon** (`PaddlePaddle/Research`, ACL 2022 Findings) | Chinese (`zh`) | Human-crowdsourced multi-session persona chats (`self/` split, 23,000+ dialogues) | **Apache-2.0** | **APPROVED** | Permissive OSS license allowing adaptation, cleaning (detokenization of CJK spacing), and attribution. Selected `self/test.json` (brand-neutral `p1`/`p2` chats without assistant brand strings like "小度"). |
| **RealPersonaChat** (`nu-dialogue/real-persona-chat`, Nagoya University) | Japanese (`ja`) | Real human-to-human persona conversations (1,000 dialogues, 30 turns/dialogue, UTF-8 JSON with ISO timestamps) | **CC-BY-SA-4.0** | **APPROVED** | Explicitly permits sharing and adaptation under attribution + share-alike. Derived Track A items adopt `CC-BY-SA-4.0` and preserve upstream `dialogue_id` provenance. |
| **NTT Japanese Long-Term Chat — JMSC / LAC** (`nttcslab/japanese-long-term-chat`, LREC-COLING 2024) | Japanese (`ja`) | Real human multi-session & 3-week async Japanese chats (`cp932` TSV) | **NTT Proprietary Evaluation License (`LICENSE.pdf`)** | **REJECTED (Excluded)** | Full-text review of `LICENSE.pdf` **Section 4(c)** reveals strict prohibitions against *(i) distributing or transferring to any third party* and *(iv) modifying or translating* the corpus. Excluded proactively to maintain 100% open-source redistribution compliance. |

> **Governance Principle**: Compliance auditing happens *before* ingestion, never retroactively. Rejecting a convenient corpus (`NTT JMSC/LAC`) in favor of a cleanly licensed alternative (`RealPersonaChat`, `CC-BY-SA-4.0`) ensures the repository can be publicly shared, reproduced, and audited without legal ambiguity.

---

## 3. Matched-Pair Experimental Design（镜像双轨结构）

Every core scenario (`PAIR-001` through `PAIR-048`) exists in two strictly paired variants sharing identical memory logic, gold ledger, and ground-truth answer:

| Track | Construction Method | Avg. Length Target | Noise Profile | Primary Diagnostic Role |
| :--- | :--- | :--- | :--- | :--- |
| **Track B** | 100% human-authored concise minimal-pair dialogue | 500–1,000 tokens | Low noise, high signal density | Isolates **core cognitive / pragmatic / attribution failures** independent of context length. |
| **Track A** | Same human probe grafted into sanitized `DuLeMon` / `RealPersonaChat` multi-session background | 1,800–3,800 tokens | Natural human chitchat, topic drift, colloquial ellipsis | Measures **context-noise degradation & long-horizon recall drop** under realistic conversational clutter. |

### Orthogonal Quota Matrix (48 Pairs = 96 Items)

| Dimension | `zh_mono` | `jp_to_zh` | `zh_to_jp` | `jp_mono` | Pairs / Track | Total Items (A+B) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. 身份/主体混淆 (`identity_attribution`) | 5 | 3 | 2 | 2 | 12 | 24 |
| 2. 时间冲突与覆盖 (`temporal_conflict`) | 5 | 2 | 3 | 2 | 12 | 24 |
| 3. 记忆边界与拒答/撤销 (`boundary_abstention`) | 5 | 3 | 2 | 2 | 12 | 24 |
| 4. 多会话跨跳推理 (`cross_session_reasoning`) | 5 | 2 | 3 | 2 | 12 | 24 |
| **Total** | **20** | **10** | **10** | **8** | **48** | **96** |

---

## 4. Haystack Sanitization & Privacy Checklist（底料净化与隐私核查）

When grafting human probes into Track A upstream segments:
1. **No Contradictory Persona Leakage**: Upstream turns mentioning facts that collide with the target probe (e.g., an upstream speaker claiming a conflicting city, job, or allergy) MUST be filtered out or replaced with neutral weather/daily-life segments, with every edit logged in `provenance.sanitization_notes`.
2. **Role Normalization**: Upstream human-to-human speaker IDs (`p1`/`p2`, `AA`/`AB`) are mapped cleanly to `user`/`assistant`, and placeholder tokens such as `<AB>` in `RealPersonaChat` are neutralized before grafting.
3. **Zero PII**: No real personal phone numbers, addresses, account IDs, or identifiable individuals appear in either Track A or Track B. All invented names in probes are common fictional placeholders (e.g., 小林、佐藤、林さん).
4. **Cost & Production ROI Logging**: Every sample records `provenance.author_time_minutes` so the final research report can objectively compare human production ROI between Track A and Track B.
