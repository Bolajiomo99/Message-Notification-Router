"""
Finds historical messages (message_history.csv) that are relevant
evidence for the current routing decision: same sender, same group,
same business, or similar text content -- ranked by a simple
similarity score. No embeddings/API calls needed, so this stays
deterministic and reproducible.
"""
from __future__ import annotations
import re

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(text):
    if not isinstance(text, str):
        return set()
    return set(_WORD_RE.findall(text.lower()))


def find_evidence(ds, msg, top_k=3):
    """Return (evidence_ids: list[str], evidence_rows: list) for a message row."""
    candidates = []
    seen = set()

    def add_all(rows):
        for r in rows:
            if r.message_id not in seen:
                seen.add(r.message_id)
                candidates.append(r)

    if isinstance(getattr(msg, "sender_user_id", None), str):
        add_all(ds.history_by_user_sender.get((msg.user_id, msg.sender_user_id), []))
    if isinstance(getattr(msg, "group_id", None), str):
        add_all(ds.history_by_user_group.get((msg.user_id, msg.group_id), []))
    if isinstance(getattr(msg, "business_id", None), str):
        add_all(ds.history_by_user_business.get((msg.user_id, msg.business_id), []))

    # If we still have nothing (e.g. pure 1:1 personal chat with no prior
    # history bucket hit), fall back to all of this user's history and
    # rank by text similarity only.
    if not candidates:
        add_all(ds.history_by_user.get(msg.user_id, []))

    cur_tokens = _tokens(getattr(msg, "message_text", None))

    def score(r):
        overlap = len(cur_tokens & _tokens(r.message_text))
        same_sender = 1 if getattr(r, "sender_user_id", None) == getattr(msg, "sender_user_id", None) else 0
        same_biz = 1 if getattr(r, "business_id", None) == getattr(msg, "business_id", None) else 0
        same_group = 1 if getattr(r, "group_id", None) == getattr(msg, "group_id", None) else 0
        return overlap * 2 + same_sender + same_biz + same_group

    ranked = sorted(candidates, key=score, reverse=True)
    ranked = [r for r in ranked if score(r) > 0][:top_k]

    return [r.message_id for r in ranked], ranked
