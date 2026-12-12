# Two-passage retrieval pilot

The 16 English AI questions in `questions_multihop.jsonl` pair existing development labels. Eight require two papers and eight combine passages in one paper. These are mostly comparison and synthesis tasks. They do not isolate sequential reasoning. Each reference concatenates the two original answer facts and `source_ids` identifies the original labels. Do not report this as an independent held-out set.

## Reproduce the offline pilot

Run from the repository root with Python 3.12.

```sh
python -m pip install -r eval/requirements-pilot.txt
python eval/compare_multihop.py
```

The 33 AI source passages from the single-hop development set serve as the entire searchable corpus. No questions or reference answers are indexed. A fixed 20-dimensional latent semantic analysis (LSA) model uses TF-IDF fitted to those passages. RRF combines LSA and BM25 ranks with constant 60. Child retrieval ranks 129 overlapping windows (260 characters, stride 200) in the same LSA space and returns unique parent passages in first-hit order. All methods return five parents.

| Offline method | Mean evidence recall at 5 | Both labels found at 5 |
| --- | ---: | ---: |
| LSA | 75.0% | 10/16 |
| BM25 | 75.0% | 10/16 |
| Reciprocal rank fusion | 75.0% | 10/16 |
| Child LSA to parent | 71.9% | 9/16 |

A single relevant hit earns half recall and zero complete credit. The small, selected corpus makes this a smoke test. It measures retrieval only. Keep the production default pending a full-corpus comparison.

## Run against the original Milvus index

Use the same PDFs and chunk IDs as the single-hop set, a running MCP server, and configured embedding and reranking credentials. These commands can incur provider costs.

```sh
python eval/run_retrieval.py --questions eval/questions_multihop.jsonl --mode dense --rerank --label two_dense
python eval/run_retrieval.py --questions eval/questions_multihop.jsonl --mode hybrid --rerank --label two_hybrid
```

Compare overall.complete@5 in eval/results/retrieval_two_*.json. The runner also records individual rankings. Child ranking is confined to the offline pilot.

## Inspect experimental layout extraction

```sh
python eval/build_chunks.py --papers papers --layout --out eval/data/layout.jsonl
```

Use domain subfolders as for the normal export. Each layout-v1 record includes a locator with PDF page, section, kind and optional DOI. The pypdf layout pass preserves horizontal spacing and groups likely table lines and short equation lines. Inspect against original pages before creating new labels. It cannot recover scanned equations, guarantee column reading order or infer merged table cells. Large blocks still split at the configured size. The new IDs are incompatible with existing gold labels. This command does not modify Milvus or change ingestion.
