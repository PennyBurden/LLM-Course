"""Replay the same multi-split questions on a selected project checkout."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


QUESTIONS = Path(__file__).resolve().parents[1] / "qa/split_comparisons.json"


def evaluate(index, response, expected, facts, labels):
    items = response.get("splits")
    if items is None:
        # A legacy single quote can earn credit for its own split. A generic refusal names none.
        source = index.lookup(response["citation"])
        items = [dict(response, scope=source["scope"])] if source else []
    checked = []
    targets = dict(expected)
    for item in items:
        scope, key = item["scope"], item["citation"]
        gold = targets.get(scope)
        if gold:
            source = index.lookup(gold)
            correct = (key == gold and item["verified"] and not item.get("missing")
                       and source["scope"] == scope and item["answer"] == source["answer"]
                       and all(term in item["answer"] for term in facts[gold]))
        else:
            correct = (gold == "" and item.get("missing") is True and not item["verified"]
                       and not key and labels[scope] in item["answer"] and not item["prompt_tokens"])
        checked.append({"scope": scope, "citation": key, "correct": correct})
    complete = [item["scope"] for item in checked] == list(targets) and all(it["correct"] for it in checked)
    return {"question": response["question"], "expected": expected, "answer": response["answer"],
            "items": checked, "complete": complete}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("."))
    parser.add_argument("--index", type=Path, default=Path("runs/qa-index"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/split-comparisons.json"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from experiment import write_json
    from qa.engine import SPLIT_LABELS, answer
    from qa.generator import EvidenceGenerator
    from qa.index import EvidenceIndex
    from tracing.qwen import MODEL_ID, REVISION

    raw = QUESTIONS.read_bytes()
    fixture = json.loads(raw)
    index = EvidenceIndex(args.index)
    model = EvidenceGenerator(args.model_dir)
    trials = [evaluate(index, answer(index, model, question), expected, fixture["facts"], SPLIT_LABELS)
              for question, expected in fixture["questions"]]
    requested = {(n, scope): key for n, row in enumerate(trials) for scope, key in row["expected"]}
    available = {pair for pair, key in requested.items() if key}
    absent = requested.keys() - available
    correct = {(n, item["scope"]) for n, row in enumerate(trials) for item in row["items"] if item["correct"]}
    metrics = {"questions": len(trials), "complete": sum(row["complete"] for row in trials),
               "available": len(available), "correct_citations": len(available & correct),
               "absent": len(absent), "identified_absent": len(absent & correct)}
    write_json(args.out, {"model": MODEL_ID, "revision": REVISION,
                          "questions_sha256": hashlib.sha256(raw).hexdigest(),
                          "index": json.loads((args.index / "manifest.json").read_text(encoding="utf-8")),
                          "metrics": metrics, "trials": trials})
    print(metrics)


if __name__ == "__main__":
    main()
