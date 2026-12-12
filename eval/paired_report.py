"""Compare the same labeled retrieval tasks, paired by question ID and method."""
import argparse
import json
from pathlib import Path


def index(report):
    out = {}
    for row in report["rows"]:
        key = (row["method"], row["id"])
        if key in out:
            raise ValueError(f"duplicate result {key}")
        out[key] = row
    return out


def paired(before, after):
    for field in ("corpus_sha256", "depth", "questions_sha256"):
        if before[field] != after[field]:
            raise ValueError(f"mismatched {field}")
    left, right = index(before), index(after)
    if not left or left.keys() != right.keys():
        raise ValueError("different or empty question/method sets")
    for method in sorted({k[0] for k in left}):
        keys = sorted(k for k in left if k[0] == method)
        gains = [i for m, i in keys if right[m, i]["complete"] and not left[m, i]["complete"]]
        losses = [i for m, i in keys if left[m, i]["complete"] and not right[m, i]["complete"]]
        cross = [k for k in keys if right[k]["type"] == "cross_paper"]
        yield dict(method=method, n=len(keys), gains=gains, losses=losses,
                   complete=[sum(side[k]["complete"] for k in keys) for side in (left, right)],
                   recall=[sum(side[k]["recall"] for k in keys) / len(keys) for side in (left, right)],
                   cross_n=len(cross),
                   cross_complete=[sum(side[k]["complete"] for k in cross) for side in (left, right)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in (args.before, args.after)]
    print(json.dumps(list(paired(*reports)), indent=2))
