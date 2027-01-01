# v0.2 Human-Authored Counterfactual Pilot Report (`deepseek/deepseek-v3.2`)

> **Scope & Honesty Notice**: This is a small-scale pilot (`n = 8` pristine, zero-distillation, human-authored counterfactual Track B probes across 4 minimal-edit families `FAM-003`–`FAM-006`). It is designed to expose concrete failure mechanisms and calibrate the deterministic rule scorer—not to claim statistical significance across models. `S0`, `S1`, and `S2` completed all `8/8` items (`24` complete runs); `S3` completed `4/8` (`FAM-003` & `FAM-004` only) before the proxy's 50-request/24h free quota returned `HTTP 429` and is reported separately.

Offline verification command:
```bash
python3 scripts/audit_v02_pilot.py --verify
```

## 1. Per-Strategy Results (`S0`–`S2` Complete `8/8`; `S3` Partial `4/8`)

| Strategy | Coverage | Human Audit Accuracy | Counterfactual Families (Both `cf_a` & `cf_b` Right, Human) | Rule `v2.0` (Pre-Fix) | Rule `v2.1` (General Fix) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `S0_raw_context` | 8/8 | **7/8 (87.5%)** | 3/4 | 3/8 (37.5%) | 4/8 (50.0%) |
| `S1_naive_summary` | 8/8 | **6/8 (75.0%)** | 3/4 | 3/8 (37.5%) | 4/8 (50.0%) |
| `S2_structured_ledger` | 8/8 | **6/8 (75.0%)** | 2/4 | 2/8 (25.0%) | 3/8 (37.5%) |
| `S3_conflict_crosslingual_gated` | 4/8 (partial) | **1/4 (25.0%)** | 0/2 | 1/4 (25.0%) | 1/4 (25.0%) |

## 2. Four Empirical Findings

1. **Japanese Zero-Anaphora Attribution Barrier (`PAIR-005-B`: `0/4` across `S0`–`S3`)**: Even with full raw context (`S0`), `deepseek/deepseek-v3.2` failed to resolve the omitted Japanese subject (`高橋先輩` in S1 → `水曜に直接会うのはちょっと厳しいらしくて、オンラインに変えたいって言ってた` in S2), answering *"无法确认是谁提出的"*. In the minimal-edit counterfactual (`PAIR-006-B`, explicit `私のほうが`), `S0` and `S2` both succeeded.
2. **Memory Compression Tax on Attribution & Nuance (`S0 7/8 → S1 6/8 = S2 6/8`; `S3` partial `1/4`)**: Two-stage prose summarization (`S1`) and rigid JSON extraction (`S2`/`S3`) actively discarded non-schematized attribution and stance details—`S1` dropped user availability on `PAIR-006-B`, `S2` dropped Tanaka's deferral reply (`S2-T1`) and inverted the proposal sender on `PAIR-003-B`, and `S3` collapsed the meeting schema so both `PAIR-005-B` and `PAIR-006-B` failed.
3. **Cross-Lingual Response Language Drift (`FAM-005`, `zh_to_jp`)**: On all `6/6` complete runs across `S0`–`S2`, `deepseek/deepseek-v3.2` got the partial attribute overwrites (`3月22日`+`藏蓝` / `3月15日`+`朱红`) factually right and resisted the `S3` recency distractor (`《山海小志》`), but drifted into Chinese replies on **`4/6`** Japanese queries.
4. **Rule-Scorer Calibration Audit (`v2.0` → `v2.1` → Human)**: Running on live frontier outputs (without altering a single pre-registered alias in `data/v0_2_human/track_b.jsonl`) exposed five universal rule-scorer bug classes—Markdown `**bold**` splitting keywords, Chinese A-not-A interrogative substrings (`有没有X`, `能不能X`), quoted question-echo headers (`...吗？`, `关于“按原计划推进”`) causing both false negatives and a false positive, epistemic negation (`无法确认...`), and transition past-tense markers (`最初`, `从X改为Y`).

## 3. Deterministic Rule Scorer vs. Human Audit Calibration (`n = 28` runs)

| Scorer Version | Agreement | Cohen's κ | TP / FP / FN / TN | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v2.0` (frozen pre-pilot) | 53.6% (15/28) | 0.1947 | 8 / 1 / 12 / 7 | 0.8889 | 0.4 |
| `v2.1` (general linguistic/format fixes only) | **71.4% (20/28)** | **0.4615** | 12 / 0 / 8 / 8 | **1.0** | 0.6 |

All 8 remaining `v2.1` false negatives (`0` false positives, `100%` precision) stem from valid semantic paraphrases (e.g., *"应避免点这两类食物"*, *"川菜通常辛辣，应避免"*) against untouched pre-registered keyword lists—empirically demonstrating why `llm-memory-eval` pairs deterministic rule checks with human blind-audit calibration.
