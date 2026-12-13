"""Append freshly generated questions to eval/questions_auto.jsonl with stable ids.

generate_questions.py numbers every run from 1, so ids are rewritten here to
continue after the last one already in the file (a001, a002, ...). These
questions come straight from the generator with no human review, which is why
they live in their own file and are reported apart from the dev set.

    python eval/merge_auto_questions.py --new /tmp/new_questions.jsonl --source abc1234
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--into", type=Path, default=HERE / "questions_auto.jsonl")
    ap.add_argument("--source", default="", help="commit that added the papers, kept on each question")
    args = ap.parse_args()

    existing = [json.loads(l) for l in args.into.open(encoding="utf-8") if l.strip()] if args.into.exists() else []
    last = max((int(m.group(1)) for q in existing if (m := re.fullmatch(r"a(\d+)", q["id"]))), default=0)
    new = [json.loads(l) for l in args.new.open(encoding="utf-8") if l.strip()]

    with args.into.open("a", encoding="utf-8") as fh:
        for n, q in enumerate(new, last + 1):
            q = {**q, "id": f"a{n:03d}", "reviewed": False, "added_in": args.source}
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"appended {len(new)} questions to {args.into.name} (now {len(existing) + len(new)})")


if __name__ == "__main__":
    main()
