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

## Neural retrieval pilot on the ai branch

The same 16 paired questions and 33 AI passages were scored on CPU with all-MiniLM-L6-v2 (mean pooling, cosine, 256 tokens) and an MS MARCO MiniLM cross-encoder (512 tokens per pair). BM25 uses lowercase word tokens. Hybrid uses reciprocal rank fusion with constant 60. Child ranking uses the same character windows as the first pilot. Each reranked method selects unique parents first and scores whole parent text. Shared query-parent pairs are computed once per question. The candidate depth applies only to reranked methods.

| Method | Recall@5, depth 30 | Complete@5, depth 30 | Cross-paper complete, depth 30 | Complete@5, depth 10 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 75.0% | 10/16 | 3/8 | 10/16 |
| BM25 | 75.0% | 10/16 | 3/8 | 10/16 |
| Hybrid | 84.4% | 12/16 | 5/8 | 12/16 |
| Dense + rerank | 78.1% | 9/16 | 2/8 | 9/16 |
| Hybrid + rerank | 78.1% | 9/16 | 2/8 | 9/16 |
| Child + parent rerank | 78.1% | 9/16 | 2/8 | 10/16 |

Hybrid recovered both labels on m012 and m015 where dense missed one or more. At depth 30 reranking lost complete coverage on m012, m013 and m015 relative to hybrid. With only 33 parents the candidate sets overlap heavily. Use the results to choose follow-up experiments, not to change production defaults.

### Reproduction

From the repository root with Python 3.12 and Bash, download the two public ONNX models into ignored local storage. The checksum check detects changes to the upstream files.

```bash
python -m pip install -r eval/requirements-neural.txt
for repo in sentence-transformers/all-MiniLM-L6-v2 cross-encoder/ms-marco-MiniLM-L-6-v2; do
  dir="eval/data/models/${repo##*/}"
  mkdir -p "$dir"
  for file in tokenizer.json onnx/model.onnx; do
    curl -fsSL "https://huggingface.co/$repo/resolve/main/$file" -o "$dir/${file##*/}"
  done
done
(cd eval/data/models && sha256sum -c ../../neural-models.sha256)
python eval/neural_pilot.py --models eval/data/models
python eval/neural_pilot.py --models eval/data/models --depth 10 --out eval/results/neural10.json
```

The JSON reports contain model hashes, the corpus digest and per-question top-five identifiers. Use a separate output path for each run. To increase difficulty, pass a default build_chunks.py export via --chunks or install pymilvus>=2.5.4,<2.6 and pass --milvus COLLECTION with MILVUS_URI and MILVUS_TOKEN in the environment. The collection must already be loaded. The reader checks all 33 original passages against the AI subset before scoring. It rejects changed labels, duplicates and layout exports. It reads text only and recomputes embeddings locally. For production Voyage and Milvus rankings use the live commands above.

## BGE versus MiniLM

The BGE suite uses community quantized ONNX exports of [BGE-M3](https://huggingface.co/Xenova/bge-m3) and [BGE-Reranker-v2-M3](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX). BGE-M3 uses normalized first-token embeddings. Both suites use the same 256/512 token limits, 30 candidates, local BM25 and reciprocal rank fusion. Tokenizers differ. This compares two end-to-end model configurations, including quantization. BGE-M3's own sparse and multi-vector outputs are outside the experiment.

Install the neural requirements and download MiniLM as above. From the repository root run the following in Bash.

```bash
set -e
for repo in Xenova/bge-m3 onnx-community/bge-reranker-v2-m3-ONNX; do
  dir="eval/data/models/${repo##*/}"
  mkdir -p "$dir"
  for file in tokenizer.json onnx/model_quantized.onnx; do
    curl -fsSL "https://huggingface.co/$repo/resolve/main/$file" -o "$dir/${file##*/}"
  done
done
(cd eval/data/models && sha256sum -c ../../bge-models.sha256)
python eval/neural_pilot.py --models eval/data/models --suite minilm
python eval/neural_pilot.py --models eval/data/models --suite bge
python eval/paired_report.py eval/results/neural.json eval/results/bge.json
```

Regenerate older JSON reports to include the question fingerprint. Arrays in the comparison follow input order. Gains and losses measure changes in complete top-five evidence coverage.

### Paired results on the 33-passage development sample

| Method | MiniLM complete | BGE complete | BGE recall@5 | BGE cross-paper complete |
| --- | ---: | ---: | ---: | ---: |
| Dense | 10/16 | 12/16 | 84.4% | 5/8 |
| BM25 control | 10/16 | 10/16 | 75.0% | 3/8 |
| Hybrid | 12/16 | 13/16 | 90.6% | 6/8 |
| Dense + rerank | 9/16 | 11/16 | 84.4% | 4/8 |
| Hybrid + rerank | 9/16 | 12/16 | 87.5% | 4/8 |
| Child + parent rerank | 9/16 | 12/16 | 87.5% | 4/8 |

[Paired changes by question](bge-comparison.json) show that m016 accounts for the entire hybrid improvement. Within BGE, reranking the hybrid candidates improved same-paper coverage from 7/8 to 8/8 but reduced cross-paper coverage from 6/8 to 4/8. The BM25 control was unchanged. The BGE run took about 210 seconds on a shared two-vCPU environment, including model loading and all variants. This is a retrieval pilot on reused development examples. Validate against a larger independent corpus before changing any defaults.
