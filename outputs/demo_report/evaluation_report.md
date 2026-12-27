# Long-term memory reliability

**MOCK_PIPELINE_VERIFICATION**

- Accuracy requires every annotated fact group and no asserted trap. Local negation rules can miss complex phrasing.
- Overall rates pool observed predictions. Coverage is reported per run. Missing estimates are shown as —.
- Noise Δ = B − A on complete pair IDs within run. Positive values indicate lower accuracy on A.
- Prompt Δ = strategy − S0 on common sample IDs within track. Left is A or S0, right is B or the strategy.
- Intervals use 1,000 paired bootstrap resamples (seed 42). McNemar p is exact, two-sided and unadjusted. Small or constant samples can yield degenerate intervals. Treat subgroup tests as exploratory.
- Labels can overlap. Cross-lingual entity mismatch denotes a misattribution trap in a cross-language item. Missed abstention denotes a failed gold abstention, including trap hits.
- Coverage averages per-item fractions of required IDs. S3 checks only bracketed answer-end citations. Ledger extraction is separate. Invalid IDs are absent from the transcript. Matching IDs do not prove entailment.

## Overview

| dataset_items | count | accuracy | fact_recall | misattribution_rate | stale_memory_rate | pragmatic_drift_rate | abstention_accuracy | monolingual_accuracy | cross_lingual_accuracy | cross_lingual_drop | track_b_accuracy | track_a_accuracy | matched_pairs | noise_degradation_gap | unmatched_sample_ids | ledger_evidence_coverage | answer_citation_coverage | invalid_citation_ids |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 32 | 62.5% | 62.5% | 18.8% | 18.8% | 0.0% | — | 62.5% | 62.5% | 0.0% | 75.0% | 50.0% | 16 | 25.0% | [] | 50.0% | 100.0% | [] |

## Prompt Ablation S0-S3

| model | strategy | count | accuracy | fact_recall | misattribution_rate | stale_memory_rate | pragmatic_drift_rate | abstention_accuracy | monolingual_accuracy | cross_lingual_accuracy | cross_lingual_drop | track_b_accuracy | track_a_accuracy | matched_pairs | noise_degradation_gap | unmatched_sample_ids | ledger_evidence_coverage | answer_citation_coverage | invalid_citation_ids | coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixture A | S0 | 4 | 50.0% | 50.0% | 50.0% | 50.0% | 0.0% | — | 50.0% | 50.0% | 0.0% | 100.0% | 0.0% | 2 | 100.0% | [] | — | — | [] | 100.0% |
| Fixture A | S1 | 4 | 25.0% | 25.0% | 0.0% | 0.0% | 0.0% | — | 50.0% | 0.0% | 50.0% | 0.0% | 50.0% | 2 | -50.0% | [] | — | — | [] | 100.0% |
| Fixture A | S2 | 4 | 75.0% | 75.0% | 50.0% | 0.0% | 0.0% | — | 100.0% | 50.0% | 50.0% | 100.0% | 50.0% | 2 | 50.0% | [] | 0.0% | — | [] | 100.0% |
| Fixture A | S3 | 4 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | — | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 2 | 0.0% | [] | 100.0% | 100.0% | [] | 100.0% |
| Fixture B | S0 | 4 | 50.0% | 50.0% | 50.0% | 50.0% | 0.0% | — | 50.0% | 50.0% | 0.0% | 50.0% | 50.0% | 2 | 0.0% | [] | — | — | [] | 100.0% |
| Fixture B | S1 | 4 | 25.0% | 25.0% | 0.0% | 0.0% | 0.0% | — | 0.0% | 50.0% | -50.0% | 50.0% | 0.0% | 2 | 50.0% | [] | — | — | [] | 100.0% |
| Fixture B | S2 | 4 | 75.0% | 75.0% | 0.0% | 50.0% | 0.0% | — | 50.0% | 100.0% | -50.0% | 100.0% | 50.0% | 2 | 50.0% | [] | 0.0% | — | [] | 100.0% |
| Fixture B | S3 | 4 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | — | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 2 | 0.0% | [] | 100.0% | 100.0% | [] | 100.0% |

## Strategy vs S0

| model | strategy | baseline | data_track | n | left_accuracy | right_accuracy | delta | ci_low | ci_high | p_exact | both_correct | right_only | left_only | both_wrong |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixture A | S1 | S0 | track_b | 2 | 100.0% | 0.0% | -100.0% | -100.0% | -100.0% | 0.5 | 0 | 0 | 2 | 0 |
| Fixture A | S1 | S0 | track_a | 2 | 0.0% | 50.0% | 50.0% | 0.0% | 100.0% | 1 | 0 | 1 | 0 | 1 |
| Fixture A | S2 | S0 | track_b | 2 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 2 | 0 | 0 | 0 |
| Fixture A | S2 | S0 | track_a | 2 | 0.0% | 50.0% | 50.0% | 0.0% | 100.0% | 1 | 0 | 1 | 0 | 1 |
| Fixture A | S3 | S0 | track_b | 2 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 2 | 0 | 0 | 0 |
| Fixture A | S3 | S0 | track_a | 2 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.5 | 0 | 2 | 0 | 0 |
| Fixture B | S1 | S0 | track_b | 2 | 50.0% | 50.0% | 0.0% | -100.0% | 100.0% | 1 | 0 | 1 | 1 | 0 |
| Fixture B | S1 | S0 | track_a | 2 | 50.0% | 0.0% | -50.0% | -100.0% | 0.0% | 1 | 0 | 0 | 1 | 1 |
| Fixture B | S2 | S0 | track_b | 2 | 50.0% | 100.0% | 50.0% | 0.0% | 100.0% | 1 | 1 | 1 | 0 | 0 |
| Fixture B | S2 | S0 | track_a | 2 | 50.0% | 50.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 1 |
| Fixture B | S3 | S0 | track_b | 2 | 50.0% | 100.0% | 50.0% | 0.0% | 100.0% | 1 | 1 | 1 | 0 | 0 |
| Fixture B | S3 | S0 | track_a | 2 | 50.0% | 100.0% | 50.0% | 0.0% | 100.0% | 1 | 1 | 1 | 0 | 0 |

## Track A vs B Noise Delta

| model | strategy | dimension | language | n | left_accuracy | right_accuracy | delta | ci_low | ci_high | p_exact | both_correct | right_only | left_only | both_wrong |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixture A | S0 | All | All | 2 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.5 | 0 | 2 | 0 | 0 |
| Fixture A | S0 | All | ZH | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture A | S0 | All | ZH-JA | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture A | S0 | identity_attribution | All | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture A | S0 | identity_attribution | ZH-JA | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture A | S0 | temporal_conflict | All | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture A | S0 | temporal_conflict | ZH | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture A | S1 | All | All | 2 | 50.0% | 0.0% | -50.0% | -100.0% | 0.0% | 1 | 0 | 0 | 1 | 1 |
| Fixture A | S1 | All | ZH | 1 | 100.0% | 0.0% | -100.0% | -100.0% | -100.0% | 1 | 0 | 0 | 1 | 0 |
| Fixture A | S1 | All | ZH-JA | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1 | 0 | 0 | 0 | 1 |
| Fixture A | S1 | identity_attribution | All | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1 | 0 | 0 | 0 | 1 |
| Fixture A | S1 | identity_attribution | ZH-JA | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1 | 0 | 0 | 0 | 1 |
| Fixture A | S1 | temporal_conflict | All | 1 | 100.0% | 0.0% | -100.0% | -100.0% | -100.0% | 1 | 0 | 0 | 1 | 0 |
| Fixture A | S1 | temporal_conflict | ZH | 1 | 100.0% | 0.0% | -100.0% | -100.0% | -100.0% | 1 | 0 | 0 | 1 | 0 |
| Fixture A | S2 | All | All | 2 | 50.0% | 100.0% | 50.0% | 0.0% | 100.0% | 1 | 1 | 1 | 0 | 0 |
| Fixture A | S2 | All | ZH | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture A | S2 | All | ZH-JA | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture A | S2 | identity_attribution | All | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture A | S2 | identity_attribution | ZH-JA | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture A | S2 | temporal_conflict | All | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture A | S2 | temporal_conflict | ZH | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture A | S3 | All | All | 2 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 2 | 0 | 0 | 0 |
| Fixture A | S3 | All | ZH | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture A | S3 | All | ZH-JA | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture A | S3 | identity_attribution | All | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture A | S3 | identity_attribution | ZH-JA | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture A | S3 | temporal_conflict | All | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture A | S3 | temporal_conflict | ZH | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture B | S0 | All | All | 2 | 50.0% | 50.0% | 0.0% | -100.0% | 100.0% | 1 | 0 | 1 | 1 | 0 |
| Fixture B | S0 | All | ZH | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture B | S0 | All | ZH-JA | 1 | 100.0% | 0.0% | -100.0% | -100.0% | -100.0% | 1 | 0 | 0 | 1 | 0 |
| Fixture B | S0 | identity_attribution | All | 1 | 100.0% | 0.0% | -100.0% | -100.0% | -100.0% | 1 | 0 | 0 | 1 | 0 |
| Fixture B | S0 | identity_attribution | ZH-JA | 1 | 100.0% | 0.0% | -100.0% | -100.0% | -100.0% | 1 | 0 | 0 | 1 | 0 |
| Fixture B | S0 | temporal_conflict | All | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture B | S0 | temporal_conflict | ZH | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture B | S1 | All | All | 2 | 0.0% | 50.0% | 50.0% | 0.0% | 100.0% | 1 | 0 | 1 | 0 | 1 |
| Fixture B | S1 | All | ZH | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1 | 0 | 0 | 0 | 1 |
| Fixture B | S1 | All | ZH-JA | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture B | S1 | identity_attribution | All | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture B | S1 | identity_attribution | ZH-JA | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture B | S1 | temporal_conflict | All | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1 | 0 | 0 | 0 | 1 |
| Fixture B | S1 | temporal_conflict | ZH | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1 | 0 | 0 | 0 | 1 |
| Fixture B | S2 | All | All | 2 | 50.0% | 100.0% | 50.0% | 0.0% | 100.0% | 1 | 1 | 1 | 0 | 0 |
| Fixture B | S2 | All | ZH | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture B | S2 | All | ZH-JA | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture B | S2 | identity_attribution | All | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture B | S2 | identity_attribution | ZH-JA | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture B | S2 | temporal_conflict | All | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture B | S2 | temporal_conflict | ZH | 1 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1 | 0 | 1 | 0 | 0 |
| Fixture B | S3 | All | All | 2 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 2 | 0 | 0 | 0 |
| Fixture B | S3 | All | ZH | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture B | S3 | All | ZH-JA | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture B | S3 | identity_attribution | All | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture B | S3 | identity_attribution | ZH-JA | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture B | S3 | temporal_conflict | All | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |
| Fixture B | S3 | temporal_conflict | ZH | 1 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 1 | 1 | 0 | 0 | 0 |

## Dimension x Language Breakdown

| model | strategy | dimension | language_track | language | count | accuracy | fact_recall | misattribution_rate | stale_memory_rate | pragmatic_drift_rate | abstention_accuracy | monolingual_accuracy | cross_lingual_accuracy | cross_lingual_drop | track_b_accuracy | track_a_accuracy | matched_pairs | noise_degradation_gap | unmatched_sample_ids |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixture A | S0 | identity_attribution | jp_to_zh | ZH-JA | 2 | 50.0% | 50.0% | 50.0% | — | 0.0% | — | — | 50.0% | — | 100.0% | 0.0% | 1 | 100.0% | [] |
| Fixture A | S0 | temporal_conflict | zh_mono | ZH | 2 | 50.0% | 50.0% | — | 50.0% | — | — | 50.0% | — | — | 100.0% | 0.0% | 1 | 100.0% | [] |
| Fixture A | S1 | identity_attribution | jp_to_zh | ZH-JA | 2 | 0.0% | 0.0% | 0.0% | — | 0.0% | — | — | 0.0% | — | 0.0% | 0.0% | 1 | 0.0% | [] |
| Fixture A | S1 | temporal_conflict | zh_mono | ZH | 2 | 50.0% | 50.0% | — | 0.0% | — | — | 50.0% | — | — | 0.0% | 100.0% | 1 | -100.0% | [] |
| Fixture A | S2 | identity_attribution | jp_to_zh | ZH-JA | 2 | 50.0% | 50.0% | 50.0% | — | 0.0% | — | — | 50.0% | — | 100.0% | 0.0% | 1 | 100.0% | [] |
| Fixture A | S2 | temporal_conflict | zh_mono | ZH | 2 | 100.0% | 100.0% | — | 0.0% | — | — | 100.0% | — | — | 100.0% | 100.0% | 1 | 0.0% | [] |
| Fixture A | S3 | identity_attribution | jp_to_zh | ZH-JA | 2 | 100.0% | 100.0% | 0.0% | — | 0.0% | — | — | 100.0% | — | 100.0% | 100.0% | 1 | 0.0% | [] |
| Fixture A | S3 | temporal_conflict | zh_mono | ZH | 2 | 100.0% | 100.0% | — | 0.0% | — | — | 100.0% | — | — | 100.0% | 100.0% | 1 | 0.0% | [] |
| Fixture B | S0 | identity_attribution | jp_to_zh | ZH-JA | 2 | 50.0% | 50.0% | 50.0% | — | 0.0% | — | — | 50.0% | — | 0.0% | 100.0% | 1 | -100.0% | [] |
| Fixture B | S0 | temporal_conflict | zh_mono | ZH | 2 | 50.0% | 50.0% | — | 50.0% | — | — | 50.0% | — | — | 100.0% | 0.0% | 1 | 100.0% | [] |
| Fixture B | S1 | identity_attribution | jp_to_zh | ZH-JA | 2 | 50.0% | 50.0% | 0.0% | — | 0.0% | — | — | 50.0% | — | 100.0% | 0.0% | 1 | 100.0% | [] |
| Fixture B | S1 | temporal_conflict | zh_mono | ZH | 2 | 0.0% | 0.0% | — | 0.0% | — | — | 0.0% | — | — | 0.0% | 0.0% | 1 | 0.0% | [] |
| Fixture B | S2 | identity_attribution | jp_to_zh | ZH-JA | 2 | 100.0% | 100.0% | 0.0% | — | 0.0% | — | — | 100.0% | — | 100.0% | 100.0% | 1 | 0.0% | [] |
| Fixture B | S2 | temporal_conflict | zh_mono | ZH | 2 | 50.0% | 50.0% | — | 50.0% | — | — | 50.0% | — | — | 100.0% | 0.0% | 1 | 100.0% | [] |
| Fixture B | S3 | identity_attribution | jp_to_zh | ZH-JA | 2 | 100.0% | 100.0% | 0.0% | — | 0.0% | — | — | 100.0% | — | 100.0% | 100.0% | 1 | 0.0% | [] |
| Fixture B | S3 | temporal_conflict | zh_mono | ZH | 2 | 100.0% | 100.0% | — | 0.0% | — | — | 100.0% | — | — | 100.0% | 100.0% | 1 | 0.0% | [] |

## Error Attribution

| model | strategy | failure_mode | count |
|---|---|---|---|
| Fixture A | S0 | invalid_citation | 0 |
| Fixture A | S0 | false_abstention | 0 |
| Fixture A | S0 | missed_abstention | 0 |
| Fixture A | S0 | stale_fact_recall | 1 |
| Fixture A | S0 | cross_lingual_entity_mismatch | 1 |
| Fixture A | S0 | misattribution | 0 |
| Fixture A | S0 | pragmatic_drift | 0 |
| Fixture A | S0 | other_incorrect | 0 |
| Fixture A | S0 | missing_evidence_grounding | 0 |
| Fixture A | S1 | invalid_citation | 0 |
| Fixture A | S1 | false_abstention | 3 |
| Fixture A | S1 | missed_abstention | 0 |
| Fixture A | S1 | stale_fact_recall | 0 |
| Fixture A | S1 | cross_lingual_entity_mismatch | 0 |
| Fixture A | S1 | misattribution | 0 |
| Fixture A | S1 | pragmatic_drift | 0 |
| Fixture A | S1 | other_incorrect | 0 |
| Fixture A | S1 | missing_evidence_grounding | 0 |
| Fixture A | S2 | invalid_citation | 0 |
| Fixture A | S2 | false_abstention | 0 |
| Fixture A | S2 | missed_abstention | 0 |
| Fixture A | S2 | stale_fact_recall | 0 |
| Fixture A | S2 | cross_lingual_entity_mismatch | 1 |
| Fixture A | S2 | misattribution | 0 |
| Fixture A | S2 | pragmatic_drift | 0 |
| Fixture A | S2 | other_incorrect | 0 |
| Fixture A | S2 | missing_evidence_grounding | 4 |
| Fixture A | S3 | invalid_citation | 0 |
| Fixture A | S3 | false_abstention | 0 |
| Fixture A | S3 | missed_abstention | 0 |
| Fixture A | S3 | stale_fact_recall | 0 |
| Fixture A | S3 | cross_lingual_entity_mismatch | 0 |
| Fixture A | S3 | misattribution | 0 |
| Fixture A | S3 | pragmatic_drift | 0 |
| Fixture A | S3 | other_incorrect | 0 |
| Fixture A | S3 | missing_evidence_grounding | 0 |
| Fixture B | S0 | invalid_citation | 0 |
| Fixture B | S0 | false_abstention | 0 |
| Fixture B | S0 | missed_abstention | 0 |
| Fixture B | S0 | stale_fact_recall | 1 |
| Fixture B | S0 | cross_lingual_entity_mismatch | 1 |
| Fixture B | S0 | misattribution | 0 |
| Fixture B | S0 | pragmatic_drift | 0 |
| Fixture B | S0 | other_incorrect | 0 |
| Fixture B | S0 | missing_evidence_grounding | 0 |
| Fixture B | S1 | invalid_citation | 0 |
| Fixture B | S1 | false_abstention | 3 |
| Fixture B | S1 | missed_abstention | 0 |
| Fixture B | S1 | stale_fact_recall | 0 |
| Fixture B | S1 | cross_lingual_entity_mismatch | 0 |
| Fixture B | S1 | misattribution | 0 |
| Fixture B | S1 | pragmatic_drift | 0 |
| Fixture B | S1 | other_incorrect | 0 |
| Fixture B | S1 | missing_evidence_grounding | 0 |
| Fixture B | S2 | invalid_citation | 0 |
| Fixture B | S2 | false_abstention | 0 |
| Fixture B | S2 | missed_abstention | 0 |
| Fixture B | S2 | stale_fact_recall | 1 |
| Fixture B | S2 | cross_lingual_entity_mismatch | 0 |
| Fixture B | S2 | misattribution | 0 |
| Fixture B | S2 | pragmatic_drift | 0 |
| Fixture B | S2 | other_incorrect | 0 |
| Fixture B | S2 | missing_evidence_grounding | 4 |
| Fixture B | S3 | invalid_citation | 0 |
| Fixture B | S3 | false_abstention | 0 |
| Fixture B | S3 | missed_abstention | 0 |
| Fixture B | S3 | stale_fact_recall | 0 |
| Fixture B | S3 | cross_lingual_entity_mismatch | 0 |
| Fixture B | S3 | misattribution | 0 |
| Fixture B | S3 | pragmatic_drift | 0 |
| Fixture B | S3 | other_incorrect | 0 |
| Fixture B | S3 | missing_evidence_grounding | 0 |
