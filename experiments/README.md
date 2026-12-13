# Experiment records

Written by `.github/workflows/experiment.yml` after every run on main; nothing in here is edited by hand. Each run answers the question sets with the configuration in the main README (GPT-6 Luna, fast path, Voyage-4 + rerank-3, DeepSeek judge with `judge_v2`).

Where to start:

- `latest/report.md`: the newest run in prose and tables, what changed since the run before it, and every question that didn't pass with the judge's reason.
- `index.jsonl`: one line per run, oldest first, with the headline numbers. Read this to see a trend.
- `latest/summary.json`: the newest run as structured data.

Each run has its own folder, `<date>-<commit>-<attempt>/`, with:

| file | contents |
|---|---|
| `summary.json` | config, corpus (papers per domain, papers added or failed in this run), per set: questions, `correct_and_faithful` (+ rate), `unfaithful`, `unanswered`, `correctness_2_1_0`, latency p50/p95, cost per question, retrieval metrics; `vs_previous`: newly passing / failing question ids and whether the change is a regression |
| `report.md` | the same for reading |
| `judged_<set>.jsonl` | one line per question: id, answer, `correctness` (0/1/2), `faithful`, the judge's `reason` |
| `retrieval_<set>.json` | retrieval metrics overall and by domain, and per question the rank of the gold chunk and the top 5 retrieved `(filename, chunk_id)` |

Question sets:

- `dev`: `eval/questions_single_hop.jsonl`, 104 hand-checked questions. The prompts were tuned on these.
- `auto`: `eval/questions_auto.jsonl`, generated from papers added through `corpus/papers.csv`, about three per paper, **not reviewed** (`"reviewed": false`). Rough signal only.
- `heldout`: `eval/questions_heldout.jsonl`, only when the run was started by hand with `heldout` ticked.

Things to keep in mind when reading these numbers:

- Adding papers changes the corpus, so dev scores before and after an addition are not measuring the same thing. `corpus.papers_by_domain` in each summary says what the corpus was.
- On 104 questions, two runs at around 60–80% need to differ by roughly 13 points before the gap is clearly more than noise. Use the paired comparison in `vs_previous` (exact McNemar) rather than eyeballing the averages.
- The judge is a model; it was calibrated against 20 hand labels and leans strict on faithfulness.
