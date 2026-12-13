"""Compare two judged runs question by question and decide whether the new one regressed.

Used by the eval workflow on every pull request: the baseline is the latest judged
run from main, the candidate is the PR. Averages over a few dozen questions move by
several points from sampling noise alone, so the check looks at paired flips and
only fails when the PR is worse by more than chance would explain (exact McNemar).

    python eval/compare.py --baseline judged_main.jsonl --candidate judged_pr.jsonl --out report.md
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path


def load(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, filter(str.strip, path.open(encoding="utf-8")))}


def passed(r: dict) -> bool:
    return r.get("correctness") == 2 and r.get("faithful") is True


def unfaithful(r: dict) -> bool:
    return r.get("faithful") is False


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def flips(base: dict[str, dict], cand: dict[str, dict], good) -> tuple[list[str], list[str]]:
    """(ids good in baseline but not candidate, ids good in candidate but not baseline)"""
    ids = sorted(base.keys() & cand.keys())
    lost = [i for i in ids if good(base[i]) and not good(cand[i])]
    won = [i for i in ids if good(cand[i]) and not good(base[i])]
    return lost, won


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    answered = [r for r in rows if r.get("answered")]
    lat = sorted(r["latency_s"] for r in answered if r.get("latency_s") is not None)
    return {
        "n": n,
        "passed": sum(passed(r) for r in rows),
        "unfaithful": sum(unfaithful(r) for r in rows),
        "unanswered": n - len(answered),
        "p50": lat[len(lat) // 2] if lat else None,
    }


def compare(base: dict[str, dict], cand: dict[str, dict], alpha: float) -> tuple[bool, str]:
    ids = base.keys() & cand.keys()
    b_rows, c_rows = [base[i] for i in ids], [cand[i] for i in ids]
    sb, sc = summary(b_rows), summary(c_rows)

    lost, won = flips(base, cand, passed)
    p_pass = mcnemar_p(len(lost), len(won))
    newly_bad, newly_ok = flips(base, cand, lambda r: not unfaithful(r))
    p_faith = mcnemar_p(len(newly_bad), len(newly_ok))

    reasons = []
    if len(lost) > len(won) and p_pass < alpha:
        reasons.append(f"correct-and-faithful dropped: {len(lost)} lost vs {len(won)} gained (p = {p_pass:.3f})")
    if len(newly_bad) > len(newly_ok) and p_faith < alpha:
        reasons.append(f"more unfaithful answers: {len(newly_bad)} new vs {len(newly_ok)} fixed (p = {p_faith:.3f})")
    # unanswered questions usually mean the service broke, not that the model got worse
    if sc["unanswered"] > sb["unanswered"] + max(2, len(ids) // 10):
        reasons.append(f"unanswered went from {sb['unanswered']} to {sc['unanswered']}")

    def pct(x: int, n: int) -> str:
        return f"{x} ({x / n:.0%})" if n else "-"

    def sec(x: float | None) -> str:
        return f"{x:.1f} s" if x is not None else "-"

    n = len(ids)
    lines = [
        f"### Eval: {n} questions, {'**regression**' if reasons else 'no regression'}",
        "",
        "| | main | this PR |",
        "|---|---:|---:|",
        f"| correct and faithful | {pct(sb['passed'], n)} | {pct(sc['passed'], n)} |",
        f"| unfaithful | {sb['unfaithful']} | {sc['unfaithful']} |",
        f"| unanswered | {sb['unanswered']} | {sc['unanswered']} |",
        f"| latency p50 | {sec(sb['p50'])} | {sec(sc['p50'])} |",
        "",
        f"Paired: {len(won)} questions newly pass, {len(lost)} newly fail (McNemar p = {p_pass:.2f}); "
        f"{len(newly_ok)} stop being unfaithful, {len(newly_bad)} start (p = {p_faith:.2f}).",
    ]
    if reasons:
        lines += ["", "Failing because:"] + [f"- {r}" for r in reasons]
    for title, group in (("Newly failing", lost), ("Newly passing", won)):
        if group:
            lines += ["", f"<details><summary>{title} ({len(group)})</summary>", ""]
            for i in group:
                r = cand[i]
                note = (r.get("reason") or "").replace("\n", " ")[:160]
                lines.append(f"- `{i}` correctness {r.get('correctness')}, faithful {r.get('faithful')}: {note}")
            lines += ["", "</details>"]
    return bool(reasons), "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", type=Path, help="write the markdown report here as well")
    args = ap.parse_args()

    cand = load(args.candidate)
    if not args.baseline or not args.baseline.exists():
        s = summary(list(cand.values()))
        report = (f"### Eval: {s['n']} questions, no baseline from main yet\n\n"
                  f"correct and faithful {s['passed']}, unfaithful {s['unfaithful']}, "
                  f"unanswered {s['unanswered']}\n")
        regressed = False
    else:
        regressed, report = compare(load(args.baseline), cand, args.alpha)

    print(report)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    return 1 if regressed else 0


if __name__ == "__main__":
    sys.exit(main())
