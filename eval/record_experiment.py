"""Collect one eval run into experiments/<id>/ so it can be read later without rerunning.

Reads what run_retrieval.py, run_agent.py and judge_answers.py left in eval/results/
for each question set, and writes:

    experiments/<id>/summary.json   every headline number, the config and the corpus
    experiments/<id>/report.md      the same in prose and tables, plus what changed
    experiments/<id>/judged_<set>.jsonl, retrieval_<set>.json   per-question detail
    experiments/latest/             a copy of the newest run
    experiments/index.jsonl         one line per run, oldest first

The comparison is against experiments/latest/ as it was before this run.

    python eval/record_experiment.py --id 2026-12-13-abc1234 --sets dev auto --commit abc1234
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import requests

from compare import compare, passed
from run_agent import cost_usd, load_latest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"
EXPERIMENTS = ROOT / "experiments"
RETRIEVAL_KEYS = ("recall@1", "recall@3", "recall@5", "recall@10", "mrr",
                  "lenient_recall@1", "lenient_recall@5", "lenient_mrr", "paper_hit@5")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()] if path.exists() else []


def pct(values: list[float], p: float) -> float | None:
    s = sorted(values)
    return round(s[min(int(len(s) * p), len(s) - 1)], 2) if s else None


def set_summary(name: str) -> dict | None:
    judged = load_jsonl(RESULTS / f"judged_{name}.jsonl")
    if not judged:
        return None
    n = len(judged)
    graded = [r for r in judged if r.get("answered") and r.get("correctness") is not None]
    answers = load_latest(RESULTS / f"answers_{name}.jsonl") if (RESULTS / f"answers_{name}.jsonl").exists() else []
    ok = [a for a in answers if not a["error"]]
    costs = [c for c in (cost_usd(a["usage"]) for a in ok if a.get("usage")) if c is not None]
    out = {
        "questions": n,
        "correct_and_faithful": sum(passed(r) for r in judged),
        "correct_and_faithful_rate": round(sum(passed(r) for r in judged) / n, 4),
        "unfaithful": sum(r.get("faithful") is False for r in graded),
        "unanswered": sum(not r.get("answered") for r in judged),
        "judge_unparseable": sum(r.get("answered") and r.get("correctness") is None for r in judged),
        "correctness_2_1_0": [sum(r["correctness"] == s for r in graded) for s in (2, 1, 0)],
        "latency_p50_s": pct([a["latency_s"] for a in ok], 0.5),
        "latency_p95_s": pct([a["latency_s"] for a in ok], 0.95),
        "cost_usd_per_question": round(sum(costs) / len(costs), 6) if costs else None,
    }
    retrieval = RESULTS / f"retrieval_{name}.json"
    if retrieval.exists():
        overall = json.loads(retrieval.read_text(encoding="utf-8"))["overall"]
        out["retrieval"] = {k: round(overall[k], 4) for k in RETRIEVAL_KEYS if overall.get(k) is not None}
    return out


def corpus_stats(api: str) -> dict | None:
    try:
        r = requests.get(f"{api}/stats", timeout=30)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


def write_report(summary: dict, comparison: str | None, failures: dict[str, list[dict]]) -> str:
    c = summary["corpus"]
    lines = [f"# Experiment {summary['id']}", "",
             f"Commit `{summary['commit']}`, triggered by {summary['trigger']}, {summary['created_at']}.", ""]
    if c.get("papers_by_domain"):
        lines.append("Corpus: " + ", ".join(f"{k} {v}" for k, v in c["papers_by_domain"].items()) + " papers.")
    if c.get("added"):
        lines += ["", "Added in this run:"] + [f"- {p['title']} ({p['arxiv_id']}, {p['domain']}, {p['chunks']} chunks)"
                                               for p in c["added"]]
    if c.get("failed"):
        lines += ["", "Failed to add:"] + [f"- {p['arxiv_id']}: {p['error']}" for p in c["failed"]]

    lines += ["", "| set | questions | correct & faithful | unfaithful | unanswered | R@1 | MRR | p50 | $/question |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in summary["sets"].items():
        r = s.get("retrieval", {})
        lines.append(f"| {name} | {s['questions']} | {s['correct_and_faithful']} ({s['correct_and_faithful_rate']:.1%}) "
                     f"| {s['unfaithful']} | {s['unanswered']} | {r.get('recall@1', '-')} | {r.get('mrr', '-')} "
                     f"| {s['latency_p50_s']} s | {s['cost_usd_per_question']} |")
    if "auto" in summary["sets"]:
        lines += ["", "The auto set is generated from newly added papers and has not been reviewed by hand; "
                      "treat its scores as a rough signal."]

    lines += ["", "## Compared with the previous run (dev set)", "",
              comparison if comparison else "No previous run to compare with."]

    for name, rows in failures.items():
        if rows:
            lines += ["", f"## Not passing on {name} ({len(rows)})", ""]
            for r in rows:
                reason = (r.get("reason") or "").replace("\n", " ")[:200]
                lines.append(f"- `{r['id']}` correctness {r.get('correctness')}, faithful {r.get('faithful')}: {reason}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--sets", nargs="+", default=["dev"], help="labels used for the runs, e.g. dev auto")
    ap.add_argument("--commit", default="")
    ap.add_argument("--trigger", default="manual")
    ap.add_argument("--added", type=Path, help="summary written by scripts/add_papers.py")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--llm-model", default="openai:gpt-6-luna")
    ap.add_argument("--judge-model", default="deepseek:deepseek-chat")
    args = ap.parse_args()

    added = json.loads(args.added.read_text(encoding="utf-8")) if args.added and args.added.exists() else {}
    sets = {name: s for name in args.sets if (s := set_summary(name))}
    summary = {
        "id": args.id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": args.commit,
        "trigger": args.trigger,
        "config": {"llm_model": args.llm_model, "agent_mode": "fast", "embedding": "voyage-4",
                   "retrieval": "dense + rerank-3", "judge_model": args.judge_model, "judge_prompt": "judge_v2"},
        "corpus": {"papers_by_domain": corpus_stats(args.api),
                   "added": added.get("added", []), "failed": added.get("failed", [])},
        "sets": sets,
    }

    latest = EXPERIMENTS / "latest"
    prev_dev = latest / "judged_dev.jsonl"
    comparison = None
    if "dev" in sets and prev_dev.exists():
        prev = {r["id"]: r for r in load_jsonl(prev_dev)}
        cur = {r["id"]: r for r in load_jsonl(RESULTS / "judged_dev.jsonl")}
        regressed, comparison = compare(prev, cur, alpha=0.05)
        prev_summary = json.loads((latest / "summary.json").read_text(encoding="utf-8"))
        summary["vs_previous"] = {
            "previous": prev_summary["id"],
            "regressed": regressed,
            "newly_passing": sorted(i for i in cur.keys() & prev.keys() if passed(cur[i]) and not passed(prev[i])),
            "newly_failing": sorted(i for i in cur.keys() & prev.keys() if passed(prev[i]) and not passed(cur[i])),
        }
        comparison = comparison.replace("| main | this PR |", f"| {prev_summary['id']} | this run |")

    failures = {name: [r for r in load_jsonl(RESULTS / f"judged_{name}.jsonl") if not passed(r)] for name in sets}

    out = EXPERIMENTS / args.id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(write_report(summary, comparison, failures), encoding="utf-8")
    for name in sets:
        shutil.copy(RESULTS / f"judged_{name}.jsonl", out / f"judged_{name}.jsonl")
        retrieval = RESULTS / f"retrieval_{name}.json"
        if retrieval.exists():
            data = json.loads(retrieval.read_text(encoding="utf-8"))
            # keep the top 5 per question; the full top 10 adds bulk without adding much
            for row in data.get("rows", []):
                row["retrieved"] = row.get("retrieved", [])[:5]
            (out / f"retrieval_{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n",
                                                        encoding="utf-8")

    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(out, latest)
    index_row = {"id": args.id, "created_at": summary["created_at"], "commit": args.commit, "trigger": args.trigger,
                 "papers": sum((summary["corpus"]["papers_by_domain"] or {}).values()),
                 "added": len(summary["corpus"]["added"]),
                 **{f"{name}_correct_and_faithful_rate": s["correct_and_faithful_rate"] for name, s in sets.items()},
                 **{f"{name}_unfaithful": s["unfaithful"] for name, s in sets.items()},
                 **{f"{name}_recall@1": s.get("retrieval", {}).get("recall@1") for name, s in sets.items()},
                 "regressed": summary.get("vs_previous", {}).get("regressed")}
    with (EXPERIMENTS / "index.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(index_row, ensure_ascii=False) + "\n")
    print((out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
