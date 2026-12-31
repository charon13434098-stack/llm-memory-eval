"""Transparent utilities for cleaning compliant upstream corpora and grafting Track A.

Supported license-audited upstream sources:
- DuLeMon (Apache-2.0 repo; external ZIP license unconfirmed): removes academic CJK whitespace tokenization cleanly.
- RealPersonaChat (CC-BY-SA-4.0): neutralizes interlocutor placeholder tags (<AA>/<AB>).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from typing import Any

# Match spaces strictly between CJK characters or CJK punctuation
_CJK_RANGE = r"\u4e00-\u9fff\u3000-\u303f\uff00-\uffef"
_CJK_SPACE_RE = re.compile(rf"(?<=[{_CJK_RANGE}])\s+(?=[{_CJK_RANGE}])")
_CJK_BEFORE_PUNCT_RE = re.compile(r"\s+([，。！？、；：（）《》【】])")
_CJK_AFTER_PUNCT_RE = re.compile(r"([（《【])\s+")
_RPC_PLACEHOLDER_RE = re.compile(r"<[A-Z]{1,3}>(?:さん)?")


def detokenize_dulemon_zh(text: str) -> str:
    """Clean DuLeMon's word-segmented Chinese spacing while preserving English words."""
    # Strip trailing persona annotation tab if present (e.g., "\tU3,U7")
    cleaned = text.split("\t")[0].strip()
    # Strip speaker prefixes like "p1:" or "p2:"
    cleaned = re.sub(r"^(p1|p2|Usr|Bot)\s*[:：]\s*", "", cleaned)
    # Iteratively collapse spaces between CJK characters
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _CJK_SPACE_RE.sub("", cleaned)
    cleaned = _CJK_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _CJK_AFTER_PUNCT_RE.sub(r"\1", cleaned)
    return cleaned.strip()


def sanitize_realpersonachat_ja(text: str, replacement: str = "そちら") -> str:
    """Remove RealPersonaChat anonymized speaker placeholders like <AB>さん."""
    return _RPC_PLACEHOLDER_RE.sub(replacement, text).strip()


def renumber_session_turns(
    sessions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Renumber session/turn IDs cleanly and return old_turn_id -> new_turn_id mapping."""
    updated = copy.deepcopy(sessions)
    id_map: dict[str, str] = {}
    for s_idx, sess in enumerate(updated, start=1):
        new_sid = f"S{s_idx}"
        sess["session_id"] = new_sid
        for t_idx, turn in enumerate(sess["turns"], start=1):
            old_tid = turn["turn_id"]
            new_tid = f"{new_sid}-T{t_idx}"
            id_map[old_tid] = new_tid
            turn["turn_id"] = new_tid
    return updated, id_map


def graft_track_a_from_track_b(
    track_b_sample: dict[str, Any],
    filler_sessions_before: Sequence[dict[str, Any]],
    filler_sessions_between: Sequence[dict[str, Any]],
    upstream_sources: list[dict[str, Any]],
    author_time_minutes: float,
) -> dict[str, Any]:
    """Deterministically build a Track A mirror sample from Track B + sanitized human sessions.

    Preserves exact mirror invariants (`dimension`, `language_track`, `query`, `gold_answer`)
    while remapping all `evidence_turns` and `required_evidence_turns` automatically.
    """
    sample_a = copy.deepcopy(track_b_sample)
    pair_id = sample_a["pair_id"]
    sample_a["sample_id"] = f"{pair_id}-A"
    sample_a["data_track"] = "track_a"
    sample_a["provenance"]["construction_method"] = (
        "human_corpus_grafted" if upstream_sources else "human_authored_haystack"
    )
    sample_a["provenance"]["upstream_sources"] = copy.deepcopy(upstream_sources)
    sample_a["provenance"]["author_time_minutes"] = author_time_minutes

    orig_sessions = sample_a["sessions"]
    merged: list[dict[str, Any]] = []
    merged.extend(copy.deepcopy(list(filler_sessions_before)))
    merged.append(orig_sessions[0])
    merged.extend(copy.deepcopy(list(filler_sessions_between)))
    merged.extend(orig_sessions[1:])

    renumbered, id_map = renumber_session_turns(merged)
    sample_a["sessions"] = renumbered

    for rec in sample_a["gold_memory_ledger"]:
        rec["evidence_turns"] = [id_map[tid] for tid in rec["evidence_turns"]]
    sample_a["gold_answer"]["required_evidence_turns"] = [
        id_map[tid] for tid in sample_a["gold_answer"]["required_evidence_turns"]
    ]
    return sample_a
