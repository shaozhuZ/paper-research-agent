"""Offline passage retrieval pilot. All methods return the same-sized parent passages."""
import json
import re
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def load(name):
    return list(map(json.loads, (HERE / name).read_text(encoding="utf-8").splitlines()))


def key(chunk):
    return chunk["filename"], chunk["chunk_id"]


def unique_parents(ranking, parents):
    return list(dict.fromkeys(parents[i] for i in ranking))


def fuse(*rankings):
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)


def evaluate():
    import numpy as np
    from rank_bm25 import BM25Okapi
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    corpus = {key(q["gold_chunks"][0]): q["source_text"] for q in load("questions_single_hop.jsonl")
              if q["domain"] == "AI"}
    questions = load("questions_multihop.jsonl")
    gold = [{key(g) for g in q["gold_chunks"]} for q in questions]
    if not all(len(g) == 2 and g <= corpus.keys() for g in gold):
        raise ValueError("Missing or duplicate evidence")
    queries = [q["question"] for q in questions]
    parents, children = [], []
    for parent, text in corpus.items():
        for start in range(0, len(text), 200):
            parents.append(parent)
            children.append(text[start:start + 260])
            if start + 260 >= len(text):
                break

    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    matrix = vectorizer.fit_transform(corpus.values())
    svd = TruncatedSVD(n_components=20, random_state=42).fit(matrix)

    def vectors(texts):
        return normalize(svd.transform(vectorizer.transform(texts)))

    def rank(scores, ids):
        return [unique_parents(np.argsort(-row, kind="stable"), ids) for row in scores]

    def tokens(s):
        return re.findall(r"\w+", s.lower())

    ids = list(corpus)
    bm25 = BM25Okapi([tokens(s) for s in corpus.values()])
    sparse = rank([bm25.get_scores(tokens(q)) for q in queries], ids)
    dense = rank(vectors(queries) @ vectors(corpus.values()).T, ids)
    child = rank(vectors(queries) @ vectors(children).T, parents)
    hybrid = [fuse(a, b) for a, b in zip(dense, sparse)]
    print(f"{len(ids)} parents, {len(children)} children, {len(queries)} questions")
    for name, ranks in [('LSA', dense), ('BM25', sparse), ('RRF', hybrid), ('child-LSA', child)]:
        hits = [len(g.intersection(r[:5])) for g, r in zip(gold, ranks)]
        print(f"{name:12} recall@5={mean(hits)/2:.3f} complete@5={hits.count(2)}/{len(hits)}")


if __name__ == "__main__":
    evaluate()
