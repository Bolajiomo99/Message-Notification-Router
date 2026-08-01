"""
Optional refinement pass using the Anthropic API. Only runs if
ANTHROPIC_API_KEY is set in the environment -- the pipeline is fully
functional (deterministic) without it. This layer does NOT invent the
decision from scratch; it receives the rules engine's structured
verdict + context and may only rewrite `reason` for clarity or flip a
borderline `action`/`message_type` when the rules engine flags low
confidence, never touching high-confidence safety (scam/mute) calls.
"""
from __future__ import annotations
import os
import json

_client = None


def _get_client():
    global _client
    if _client is not None:
        return _client
    if not os.environ.get("ANTHROPIC_API_KEY"):
        _client = False
        return _client
    try:
        import anthropic
        _client = anthropic.Anthropic()
    except Exception:
        _client = False
    return _client


def refine(context: dict, verdict: dict) -> dict:
    """context: dict of message + user/group/business signals.
    verdict: the rules engine's output dict.
    Returns a possibly-adjusted verdict dict (same schema)."""
    client = _get_client()
    if not client:
        return verdict

    # Never let the LLM soften a high-confidence safety mute.
    if verdict["action"] == "mute" and verdict["message_type"] == "scam" and verdict["confidence"] >= 0.7:
        return verdict

    # Only spend a call on genuinely borderline cases.
    if verdict["confidence"] >= 0.8:
        return verdict

    prompt = (
        "You are refining a WhatsApp notification-routing decision made by a "
        "rules engine. Given the context and the rules engine's draft verdict, "
        "return ONLY a JSON object with keys action (notify|digest|mute), "
        "message_type (personal|urgent|event|payment|business_update|promotion|"
        "greeting|forward|spam|scam|unknown), reason (short string), "
        "confidence (0-1 float). Keep the rules engine's action/message_type "
        "unless the context clearly contradicts it. No prose, JSON only.\n\n"
        f"CONTEXT:\n{json.dumps(context, default=str)[:4000]}\n\n"
        f"DRAFT VERDICT:\n{json.dumps(verdict)}\n"
    )
    try:
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        text = text.strip().strip("`")
        if text.startswith("json"):
            text = text[4:]
        parsed = json.loads(text)
        for k in ("action", "message_type", "reason", "confidence"):
            if k in parsed:
                verdict[k] = parsed[k]
        verdict["confidence"] = round(float(max(0.0, min(1.0, verdict["confidence"]))), 2)
        return verdict
    except Exception:
        return verdict
