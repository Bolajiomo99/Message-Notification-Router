#!/usr/bin/env python3
"""
Message Notification Router -- entry point.

Usage:
    python main.py [--dataset-dir dataset] [--out dataset/output.csv] [--use-llm]

Reads dataset/messages.csv plus all context files, routes every
message to notify / digest / mute with a message_type, reason,
confidence, and evidence_message_ids, and writes output.csv with the
exact required schema.
"""
from __future__ import annotations
import argparse
import csv
import os
import sys


sys.path.insert(0, os.path.dirname(__file__))


from router.data_loader import Dataset
from router.media import ocr_image, transcribe_voice
from router.retrieval import find_evidence
from router.rules import route
from router import llm as llm_module

OUTPUT_COLUMNS = [
    "message_id", "action", "message_type", "reason", "confidence",
    "evidence_message_ids",
]


def build_full_text(ds: Dataset, msg) -> str:
    parts = []
    if isinstance(getattr(msg, "message_text", None), str):
        parts.append(msg.message_text)

    media_type = getattr(msg, "media_type", None)
    media_id = getattr(msg, "media_id", None)
    if isinstance(media_type, str) and isinstance(media_id, str):
        if media_type == "image":
            path = ds.image_path_by_id.get(media_id)
            if path:
                full_path = os.path.join(ds.dir, path)
                parts.append(ocr_image(full_path))
        elif media_type == "voice":
            path = ds.voice_path_by_id.get(media_id)
            if path:
                full_path = os.path.join(ds.dir, path)
                parts.append(transcribe_voice(full_path))

    return " ".join(p for p in parts if p)


def build_context(ds: Dataset, msg, full_text) -> dict:
    ctx = {
        "message_id": msg.message_id,
        "user_id": msg.user_id,
        "conversation_type": msg.conversation_type,
        "created_at": str(msg.created_at),
        "text": full_text,
        "forwarded_count": int(getattr(msg, "forwarded_count", 0) or 0),
    }
    user = ds.user_by_id.get(msg.user_id)
    if user is not None:
        ctx["user"] = user._asdict()
    if isinstance(getattr(msg, "group_id", None), str):
        grp = ds.group_by_id.get(msg.group_id)
        mem = ds.membership.get((msg.user_id, msg.group_id))
        if grp is not None:
            ctx["group"] = grp._asdict()
        if mem is not None:
            ctx["membership"] = mem._asdict()
    if isinstance(getattr(msg, "business_id", None), str):
        biz = ds.business_by_id.get(msg.business_id)
        hist = ds.biz_history.get((msg.user_id, msg.business_id))
        if biz is not None:
            ctx["business"] = biz._asdict()
        if hist is not None:
            ctx["business_history"] = hist._asdict()
    return ctx


def run(dataset_dir: str, out_path: str, use_llm: bool):
    ds = Dataset(dataset_dir)
    rows_out = []

    for msg in ds.messages.itertuples():
        full_text = build_full_text(ds, msg)
        evidence_ids, evidence_rows = find_evidence(ds, msg)
        verdict = route(ds, msg, full_text, evidence_ids, evidence_rows)

        if use_llm:
            ctx = build_context(ds, msg, full_text)
            verdict = llm_module.refine(ctx, verdict)

        rows_out.append({
            "message_id": msg.message_id,
            "action": verdict["action"],
            "message_type": verdict["message_type"],
            "reason": verdict["reason"],
            "confidence": verdict["confidence"],
            "evidence_message_ids": verdict["evidence_message_ids"],
        })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Wrote {len(rows_out)} predictions to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=os.path.join(os.path.dirname(__file__), "..", "dataset"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--use-llm", action="store_true",
                         help="Enable Claude-based refinement (requires ANTHROPIC_API_KEY)")
    args = parser.parse_args()

    dataset_dir = os.path.abspath(args.dataset_dir)
    out_path = args.out or os.path.join(dataset_dir, "output.csv")
    run(dataset_dir, out_path, args.use_llm)


if __name__ == "__main__":
    main()
