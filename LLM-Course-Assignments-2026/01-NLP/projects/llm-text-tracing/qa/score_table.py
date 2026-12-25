"""Join verified score quotes to the unrounded experiment records for display."""
import json
from pathlib import Path

from tracing.data import ROOT

from .engine import SPLIT_LABELS


RECORDS = {
    "a-score": ("A", "segment_comparison.json"),
    "b-score": ("B", "test_b.json"),
    "dev-score": ("DEV", "validation.json"),
}


def score_rows(items, directory=ROOT / "results"):
    rows = []
    for item in items:
        record = RECORDS.get(item["citation"])
        if not item["verified"] or not record or record[0] != item["scope"]:
            return []
        scope, filename = record
        path = Path(directory) / filename
        if not path.is_file():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        scores = (data["test_a"] if scope == "A" else data)["results"]
        char, combined = scores["char-tfidf"], scores["qwen-detect-char-source"]
        n = char["n"]
        baseline, head_tail = char["joint_score"], combined["joint_score"]
        values = (f" {n} 篇", f"字符基线的联合得分为 {baseline:.4f}", f"首尾检测配字符溯源为 {head_tail:.4f}")
        if n != combined["n"] or not all(value in item["answer"] for value in values):
            return []
        rows.append({"子集": SPLIT_LABELS[scope], "篇数": n, "字符基线": f"{baseline:.4f}",
                     "首尾检测配字符溯源": f"{head_tail:.4f}", "差值": f"{head_tail - baseline:+.4f}"})
    return rows if len(rows) > 1 else []
