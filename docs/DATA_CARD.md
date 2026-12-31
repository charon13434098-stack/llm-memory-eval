# Data Card and Collection Protocol

**Dataset Name**: Zero-Distill Matched-Pair LTM Benchmark (`ZH` / `JA` / `ZH↔JA`)  
**Target Scale**: 48 Matched Pairs = **96 Evaluation Items** (48 Track B + 48 Track A)  
**Version**: v0.1 (Schema + Exemplar Release)  
**Scope.** The 48-pair specification below is a collection target. The four sample records are development fixtures. Their embedded author, timing and review fields are declarations without independent verification. Do not count them as completed human annotation, use them to estimate labor costs, or report them as a certified non-synthetic dataset.

The [offline study](index.html) runs these fixtures as a separate diagnostic. Its speaker test draws a different sample from two existing corpora, with labels mechanically derived from the original speaker IDs. It does not contribute to the 48-pair target. The page retains short source quotations, conversation coordinates and trial outputs. The source archives and model weights are not bundled.

---

## 1. Zero-Distillation Methodology Statement（零蒸馏声明）

The following requirements apply to formal data collection. The validator checks fields, references and rule consistency. Human authorship, permissions and independent review require separate records.

1. **`distillation_free: true`**: Zero outputs from frontier LLMs (GPT-4/o, Claude, Gemini, etc.) are used as dialogue turns, memory gold labels, or ground-truth answers.
2. **`llm_generated_dialogue: false`**: All dialogue turns originate either from **100% human-authored minimal-pair scripts** (Track B) or **human-collected open-source dialogue corpora + human-authored memory probes** (Track A).
3. **Human-Grounded Adjudication & Deterministic Scoring**: Primary evaluation relies on explicit structured memory ledgers (`gold_memory_ledger`) and trap taxonomies (`forbidden_errors`) rather than uncalibrated LLM-as-a-Judge scores.

---

## 2. Upstream Open-Source Corpus Compliance Audit（上游语料合规审计记录）

Before constructing **Track A** (open-source human dialogue haystack grafting), candidate human dialogue corpora were audited at the license-text level:

| Candidate Corpus | Language | Data Origin | Audited License | Audit Decision | Rationale & Handling |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DuLeMon** (`PaddlePaddle/Research`, ACL 2022 Findings) | Chinese (`zh`) | Human-crowdsourced multi-session persona chats (`self/` split, 23,000+ dialogues) | [Apache-2.0 for the repository](https://raw.githubusercontent.com/PaddlePaddle/Research/master/LICENSE) | **Scope unconfirmed for external ZIP** | The [DuLeMon download](https://dialogue.bj.bcebos.com/Knover/DuLeMon.zip) contains no separate license file. Do not infer a grant to redistribute the complete dataset from the repository license alone. The study removes tokenization spaces in `self/test.json`. |
| **RealPersonaChat** (`nu-dialogue/real-persona-chat`, Nagoya University) | Japanese (`ja`) | Real human-to-human persona conversations (13,583 released dialogues in [v1.0.0](https://github.com/nu-dialogue/real-persona-chat/archive/refs/tags/v1.0.0.zip), UTF-8 JSON with ISO timestamps) | **CC-BY-SA-4.0** | **APPROVED** | Explicitly permits sharing and adaptation under attribution + share-alike. Derived Track A items adopt `CC-BY-SA-4.0` and preserve upstream `dialogue_id` provenance. |
| **NTT Japanese Long-Term Chat — JMSC / LAC** (`nttcslab/japanese-long-term-chat`, LREC-COLING 2024) | Japanese (`ja`) | Real human multi-session & 3-week async Japanese chats (`cp932` TSV) | **NTT Proprietary Evaluation License (`LICENSE.pdf`)** | **REJECTED (Excluded)** | Full-text review of `LICENSE.pdf` **Section 4(c)** reveals strict prohibitions against *(i) distributing or transferring to any third party* and *(iv) modifying or translating* the corpus. Excluded from both experiments. |

> **Attribution.** DuLeMon by Xu et al. and RealPersonaChat by Yamashita et al. are cited in the [repository references](../README.md#references). Japanese excerpts are selected and relabeled under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

---

## 3. Matched-Pair Experimental Design（镜像双轨结构）

Every core scenario (`PAIR-001` through `PAIR-048`) exists in two strictly paired variants sharing identical memory logic, gold ledger, and ground-truth answer:

| Track | Construction Method | Avg. Length Target | Noise Profile | Primary Diagnostic Role |
| :--- | :--- | :--- | :--- | :--- |
| **Track B** | 100% human-authored concise minimal-pair dialogue | 500–1,000 tokens | Low noise, high signal density | Isolates **core cognitive / pragmatic / attribution failures** independent of context length. |
| **Track A** | Same human probe grafted into sanitized `RealPersonaChat` (`CC-BY-SA-4.0`) or original `human_authored_haystack` multi-session background (exemplar fixtures retain a sanitized `DuLeMon` reference sample; formal Chinese collection uses original human-authored haystacks to avoid redistributing unconfirmed-license ZIP excerpts) | 1,800–3,800 tokens | Natural human chitchat, topic drift, colloquial ellipsis | Measures **context-noise degradation & long-horizon recall drop** under realistic conversational clutter. |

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
