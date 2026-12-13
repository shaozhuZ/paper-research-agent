"""Copy a collection, vectors included, from one Milvus to another (e.g. local -> Zilliz Cloud).

Nothing is re-embedded, so it costs no API calls, and the chunk ids stay the same,
which keeps every gold answer in the eval sets valid. The embedding identity stored
in the source collection's description is carried over unchanged.

    python copy_collection.py --collection research_papers_voyage4_v1 \\
        --src-uri http://localhost:19530 \\
        --dst-uri https://<cluster>.zillizcloud.com --dst-token <token>

Refuses to write into a target collection that already has rows.
"""
from __future__ import annotations

import argparse
import json

from pymilvus import MilvusClient

from mcp_tool_server import _build_index_params
from migrate_embeddings import FIELDS, digest, snapshot
from retrieval import create_collection


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", required=True)
    ap.add_argument("--src-uri", default="http://localhost:19530")
    ap.add_argument("--src-token", default="")
    ap.add_argument("--dst-uri", required=True)
    ap.add_argument("--dst-token", default="")
    ap.add_argument("--batch-size", type=int, default=200)
    args = ap.parse_args()

    src = MilvusClient(uri=args.src_uri, token=args.src_token)
    dst = MilvusClient(uri=args.dst_uri, token=args.dst_token)

    desc = src.describe_collection(args.collection)
    dim = int(next(f for f in desc["fields"] if f["name"] == "vector")["params"]["dim"])
    marker = desc.get("description", "")
    metadata = json.loads(marker.removeprefix("embedding:")) if marker.startswith("embedding:") else None
    rows = snapshot(src, args.collection, vectors=True)
    print(f"source: {len(rows)} chunks, dim {dim}, embedding {metadata}")

    if dst.has_collection(args.collection):
        if dst.get_collection_stats(args.collection)["row_count"]:
            raise SystemExit("target collection already has rows; drop it yourself or pick another name")
    else:
        index_params, _ = _build_index_params()
        create_collection(dst, args.collection, dim, index_params, metadata)

    for start in range(0, len(rows), args.batch_size):
        batch = [{**{f: r[f] for f in FIELDS}, "vector": r["vector"]} for r in rows[start:start + args.batch_size]]
        res = dst.insert(args.collection, batch)
        if res["insert_count"] != len(batch):
            raise SystemExit(f"insert stopped at {start}; drop the target and run again")
        print(f"copied {start + len(batch)}/{len(rows)}", flush=True)

    dst.flush(args.collection)
    copied = snapshot(dst, args.collection)
    if len(copied) != len(rows) or digest(copied) != digest(rows):
        raise SystemExit("row count or text differs after copying")
    print(f"done: {len(copied)} chunks match the source")


if __name__ == "__main__":
    main()
