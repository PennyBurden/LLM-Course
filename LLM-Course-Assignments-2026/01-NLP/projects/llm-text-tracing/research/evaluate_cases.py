"""Replay the fixed case lists against a project checkout and check the release labels."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


QUESTIONS = Path(__file__).resolve().parents[1] / "qa/case_lists.json"


def check_pairs(index, retrieve):
    """Pair adjacent string keys to exercise similar prefixes without running generation."""
    keys = sorted(key for key, doc in index.docs.items() if doc["kind"] == "case")
    if not keys or len(keys) % 2:
        raise ValueError("两两核对需要偶数份案例，请使用课程固定索引")
    complete = recovered = 0
    for first, second in zip(keys[::2], keys[1::2], strict=True):
        question = f"样本 {first[5:]} 和 {second[5:]} 的标注分别是什么？"
        hits = [hit["id"] for hit in retrieve(index, question, [], "", True)]
        complete += hits == [first, second]
        recovered += len({first, second}.intersection(hits))
    return {"pairs": len(keys) // 2, "complete_in_order": complete, "requested": len(keys), "found": recovered}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("."))
    parser.add_argument("--data", type=Path, default=Path("data/dataset.zip"))
    parser.add_argument("--index", type=Path, default=Path("runs/qa-index"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/case-lists.json"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from experiment import write_json
    from qa.engine import answer, retrieve
    from qa.generator import EvidenceGenerator
    from qa.index import EvidenceIndex, METHOD_NAMES
    from tracing.data import FAMILIES, LABELS, read_corpus
    from tracing.qwen import MODEL_ID, REVISION

    raw = QUESTIONS.read_bytes()
    fixture = json.loads(raw)
    index = EvidenceIndex(args.index)
    model = EvidenceGenerator(args.model_dir)
    train, dev = read_corpus(args.data)
    del dev
    gold = {}
    for _, ids in fixture["questions"]:
        for number in ids:
            absent = number in fixture["not_indexed"]
            if (index.lookup(f"case-{number}") is None) != absent:
                raise ValueError(f"当前索引中样本 {number} 的收录情况与题集不符")
            if absent:
                continue
            row = train[number]
            terms = [LABELS[row["label"]]]
            if row["label"] == 1:
                terms.append(FAMILIES[row["family"]])
            else:
                terms.append("未标注机器家族")
                if row.get("method"):
                    terms.append(METHOD_NAMES[row["method"]])
            gold[number] = terms
    del train

    trials = []
    for question, ids in fixture["questions"]:
        reply = answer(index, model, question)
        # The previous API returned one citation or a generic refusal without a case ID.
        items = reply.get("cases")
        if items is None:
            key = reply["citation"]
            items = [dict(reply, id=int(key[5:]))] if key.startswith("case-") else []
        checked = []
        for item in items:
            number = item["id"]
            key = item["citation"]
            if number in gold:
                correct = (key == f"case-{number}" and item["verified"]
                           and item["answer"] == index.lookup(key)["answer"]
                           and all(term in item["answer"] for term in gold[number]))
            else:
                correct = (number in fixture["not_indexed"] and item.get("missing") is True
                           and str(number) in item["answer"] and not key and not item["verified"])
            checked.append({"id": number, "citation": key, "correct": correct})
        complete = [item["id"] for item in checked] == ids and all(item["correct"] for item in checked)
        trials.append({"question": question, "ids": ids, "answer": reply["answer"],
                       "items": checked, "complete": complete})

    requested = [(i, number) for i, row in enumerate(trials) for number in row["ids"]]
    correct = {(i, item["id"]) for i, row in enumerate(trials) for item in row["items"] if item["correct"]}
    present = {pair for pair in requested if pair[1] in gold}
    missing = set(requested) - present
    metrics = {"questions": len(trials), "complete": sum(t["complete"] for t in trials),
               "indexed": len(present), "correct_citations": len(present & correct),
               "absent": len(missing), "identified_absent": len(missing & correct)}
    pairs = check_pairs(index, retrieve)
    write_json(args.out, {"model": MODEL_ID, "revision": REVISION,
                          "questions_sha256": hashlib.sha256(raw).hexdigest(),
                          "index": json.loads((args.index / "manifest.json").read_text(encoding="utf-8")),
                          "metrics": metrics, "retrieval_only": pairs, "labels": gold, "trials": trials})
    print(metrics)
    print(pairs)


if __name__ == "__main__":
    main()
