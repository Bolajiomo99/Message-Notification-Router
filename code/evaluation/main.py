#!/usr/bin/env python3
"""
Evaluation workflow.

The only ground-truth labels we're given are in dataset/sample_messages.csv
(disjoint from dataset/messages.csv -- it's for calibrating style/format,
not for tuning against the actual test set). This script re-runs the same
routing pipeline on those labeled rows (with labels hidden from it) and
reports accuracy, so we can sanity-check the system honestly before
submitting predictions for the real messages.csv.

Usage:
    python evaluation/main.py [--dataset-dir ../dataset]
"""
from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
from router.data_loader import Dataset
from router.retrieval import find_evidence
from router.rules import route
from router.media import ocr_image, transcribe_voice


def evaluate(dataset_dir: str):
    ds = Dataset(dataset_dir)
    sample_path = os.path.join(dataset_dir, "sample_messages.csv")
    sample = pd.read_csv(sample_path)

    total = 0
    action_correct = 0
    type_correct = 0
    both_correct = 0
    conf_errors = []
    rows = []

    for row in sample.itertuples():
        # Build a message-shaped object using only the input columns,
        # exactly what the real pipeline would see for messages.csv.
        full_text = row.message_text if isinstance(row.message_text, str) else ""
        if isinstance(getattr(row, "media_type", None), str):
            if row.media_type == "image":
                path = ds.image_path_by_id.get(row.media_id)
                if path:
                    full_text += " " + ocr_image(os.path.join(dataset_dir, path))
            elif row.media_type == "voice":
                path = ds.voice_path_by_id.get(row.media_id)
                if path:
                    full_text += " " + transcribe_voice(os.path.join(dataset_dir, path))

        evidence_ids, evidence_rows = find_evidence(ds, row)
        verdict = route(ds, row, full_text, evidence_ids, evidence_rows)

        total += 1
        a_ok = verdict["action"] == row.action
        t_ok = verdict["message_type"] == row.message_type
        action_correct += a_ok
        type_correct += t_ok
        both_correct += a_ok and t_ok
        conf_errors.append(abs(verdict["confidence"] - float(row.confidence)))

        rows.append({
            "message_id": row.message_id,
            "expected_action": row.action, "got_action": verdict["action"], "action_ok": a_ok,
            "expected_type": row.message_type, "got_type": verdict["message_type"], "type_ok": t_ok,
        })

    report = pd.DataFrame(rows)
    print(f"Evaluated on {total} labeled sample rows (sample_messages.csv)\n")
    print(f"Action accuracy:       {action_correct}/{total} = {action_correct/total:.1%}")
    print(f"Message-type accuracy: {type_correct}/{total} = {type_correct/total:.1%}")
    print(f"Both correct:          {both_correct}/{total} = {both_correct/total:.1%}")
    print(f"Mean |confidence error|: {sum(conf_errors)/len(conf_errors):.3f}")
    print()
    mismatches = report[~report.action_ok | ~report.type_ok]
    if len(mismatches):
        print(f"-- {len(mismatches)} mismatches --")
        print(mismatches.to_string(index=False))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-dir",
        default=os.path.join(os.path.dirname(__file__), "..", "..", "dataset"),
    )
    args = parser.parse_args()
    evaluate(os.path.abspath(args.dataset_dir))


if __name__ == "__main__":
    main()
