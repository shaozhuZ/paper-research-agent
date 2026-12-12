"""Paired retrieval ablation with local ONNX models and read-only corpus inputs."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from compare_multihop import HERE, fuse, key, load, unique_parents


def read_milvus(collection):
    from pymilvus import MilvusClient

    client = MilvusClient(uri=os.getenv("MILVUS_URI", "http://localhost:19530"),
                          token=os.getenv("MILVUS_TOKEN", ""))
    try:
        iterator = client.query_iterator(collection, filter='domain == "AI"', batch_size=256,
                                         output_fields=["filename", "chunk_id", "domain", "text"],
                                         consistency_level="Strong")
        try:
            while batch := iterator.next():
                yield from batch
        finally:
            iterator.close()
    finally:
        client.close()


def corpus_for(rows, sources):
    expected = {key(q["gold_chunks"][0]): q["source_text"] for q in sources if q["domain"] == "AI"}
    if rows is None:
        return expected
    corpus = {}
    for row in rows:
        if row["domain"] != "AI":
            continue
        k = key(row)
        if k in corpus or not row["text"].strip() or row.get("profile"):
            raise ValueError(f"Duplicate, blank or incompatible passage: {k}")
        corpus[k] = row["text"]
    for k, text in expected.items():
        if corpus.get(k, "").split() != text.split():
            raise ValueError(f"Missing or changed source {k}. Check the corpus and chunking profile.")
    return dict(sorted(corpus.items()))


class Encoder:
    def __init__(self, path, length, filename="model.onnx", cls_pool=False):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.cls_pool = cls_pool
        pad = "<pad>" if self.tokenizer.token_to_id("<pad>") is not None else "[PAD]"
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id(pad), pad_token=pad)
        self.tokenizer.enable_truncation(max_length=length)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path / filename), options,
                                            providers=["CPUExecutionProvider"])

    def __call__(self, texts):
        import numpy as np

        outputs = []
        for start in range(0, len(texts), 12):
            batch = self.tokenizer.encode_batch(texts[start:start + 12])
            inputs = {name: np.asarray([getattr(t, attr) for t in batch], dtype=np.int64)
                      for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                         ("token_type_ids", "type_ids"))}
            result = self.session.run(None, {x.name: inputs[x.name] for x in self.session.get_inputs()})[0]
            if result.ndim == 3:
                pooled = result[:, 0, :] if self.cls_pool else (result * inputs["attention_mask"][:, :, None]).sum(axis=1)
                result = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            outputs.append(result)
        return np.concatenate(outputs)


def compare(corpus, questions, encode, rerank, depth):
    import numpy as np
    from rank_bm25 import BM25Okapi

    ids = list(corpus)
    parents, children = [], []
    for k, text in corpus.items():
        for start in range(0, len(text), 200):
            children.append(text[start:start + 260])
            parents.append(k)
            if start + 260 >= len(text):
                break

    def tokens(text):
        return re.findall(r"\w+", text.lower())

    def rank(scores, keys):
        return unique_parents(np.argsort(-scores, kind="stable"), keys)

    sparse = BM25Okapi([tokens(t) for t in corpus.values()])
    docs = encode(list(corpus.values()))
    windows = encode(children)
    rows = []
    for q, vector in zip(questions, encode([q["question"] for q in questions]), strict=True):
        query = q["question"]
        gold = set(map(key, q["gold_chunks"]))
        if len(gold) != 2 or not gold <= corpus.keys():
            raise ValueError(q["id"])
        dense = rank(docs @ vector, ids)
        bm25 = rank(sparse.get_scores(tokens(query)), ids)
        hybrid = fuse(dense, bm25)
        child = rank(windows @ vector, parents)
        ranks = dict(dense=dense, bm25=bm25, hybrid=hybrid)
        candidates = dict(dense_rr=dense[:depth], hybrid_rr=hybrid[:depth], child_rr=child[:depth])
        union = list(dict.fromkeys(k for group in candidates.values() for k in group))
        logits = rerank([(query, corpus[k]) for k in union]).ravel()
        scores = dict(zip(union, logits.tolist(), strict=True))
        for name, group in candidates.items():
            ranks[name] = sorted(group, key=scores.get, reverse=True)
        for name, ranking in ranks.items():
            hits = len(gold.intersection(ranking[:5]))
            rows.append(dict(id=q["id"], type=q["type"], method=name, top5=ranking[:5],
                             recall=hits / len(gold), complete=hits == len(gold)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--chunks", type=Path)
    source.add_argument("--milvus", metavar="LOADED_COLLECTION")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--suite", choices=["minilm", "bge"], default="minilm")
    parser.add_argument("--depth", type=int, default=30)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.depth < 5:
        parser.error("depth must be at least five")
    rows = read_milvus(args.milvus) if args.milvus else None
    if args.chunks:
        rows = load(args.chunks.resolve())
    corpus = corpus_for(rows, load("questions_single_hop.jsonl"))
    bge = args.suite == "bge"
    filename = "model_quantized.onnx" if bge else "model.onnx"
    models = (["bge-m3", "bge-reranker-v2-m3-ONNX"] if bge else
              ["all-MiniLM-L6-v2", "ms-marco-MiniLM-L-6-v2"])
    if args.out is None:
        args.out = HERE / "results" / ("bge.json" if bge else "neural.json")
    hashes = {f"{m}/{f}": hashlib.sha256((args.models / m / f).read_bytes()).hexdigest()
              for m in models for f in (filename, "tokenizer.json")}
    questions = load("questions_multihop.jsonl")
    results = compare(corpus, questions, Encoder(args.models / models[0], 256, filename, cls_pool=bge),
                      Encoder(args.models / models[1], 512, filename), args.depth)
    digest = hashlib.sha256(json.dumps(list(corpus.items())).encode()).hexdigest()
    report = dict(suite=args.suite, models=hashes, depth=args.depth, parents=len(corpus), corpus_sha256=digest, rows=results)
    report["questions_sha256"] = hashlib.sha256(json.dumps(questions).encode()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for method in sorted({r["method"] for r in results}):
        group = [r for r in results if r["method"] == method]
        print(method, sum(r["recall"] for r in group) / len(group),
              sum(r["complete"] for r in group), "/", len(group))


if __name__ == "__main__":
    main()
