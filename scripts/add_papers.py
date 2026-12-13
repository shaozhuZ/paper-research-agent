"""Ingest every paper listed in corpus/papers.csv that hasn't been ingested yet.

For each new arXiv id: fetch the title, download the PDF, split it locally with the
same chunker index_paper uses, upload it to the running API, and check the server
indexed the same number of chunks. Each success is appended to corpus/ingested.jsonl
straight away, so a run that dies halfway can simply be started again.

The chunks of the new papers are written to --chunks-out; question generation
samples from that file, so its (filename, chunk_id) pairs match what is in Milvus.

    python scripts/add_papers.py --api http://localhost:8000
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]

DOMAINS = ("AI", "Security", "Other")
ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")
# arXiv asks automated clients to wait about 3 seconds between requests
ARXIV_PAUSE_S = 3.0
HEADERS = {"User-Agent": "paper-research-agent/1.0 (https://github.com/shaozhuZ/paper-research-agent)"}


def read_manifest(path: Path) -> list[dict]:
    rows = []
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.lstrip().startswith("#")]
    for n, row in enumerate(csv.DictReader(lines), 2):
        arxiv_id, domain = (row.get("arxiv_id") or "").strip(), (row.get("domain") or "").strip()
        if not ARXIV_ID.match(arxiv_id):
            raise SystemExit(f"{path.name} line {n}: {arxiv_id!r} is not an arXiv id like 2309.06180")
        if domain not in DOMAINS:
            raise SystemExit(f"{path.name} line {n}: domain must be one of {DOMAINS}, got {domain!r}")
        rows.append({"arxiv_id": arxiv_id, "domain": domain})
    return rows


def read_ingested(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["arxiv_id"]: r for r in map(json.loads, filter(str.strip, path.open(encoding="utf-8")))}


def arxiv_title(arxiv_id: str) -> str:
    r = requests.get("https://export.arxiv.org/api/query", params={"id_list": arxiv_id},
                     headers=HEADERS, timeout=30)
    r.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entry = ET.fromstring(r.text).find("a:entry", ns)
    title = entry.findtext("a:title", default="", namespaces=ns) if entry is not None else ""
    title = " ".join(title.split())
    if not title or title.lower() == "error":
        raise ValueError(f"arXiv has no paper {arxiv_id}")
    return title


def file_name(arxiv_id: str, title: str) -> str:
    # this name is what answers show as the source paper, so keep it readable
    safe = re.sub(r"[^\w\s.,()-]", "", title).strip()[:80].rstrip(" .,:")
    return f"{safe} [{arxiv_id}].pdf"


def download(arxiv_id: str) -> bytes:
    r = requests.get(f"https://arxiv.org/pdf/{arxiv_id}", headers=HEADERS, timeout=120)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise ValueError(f"{arxiv_id}: download is not a PDF")
    return r.content


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--manifest", type=Path, default=ROOT / "corpus" / "papers.csv")
    ap.add_argument("--ingested", type=Path, default=ROOT / "corpus" / "ingested.jsonl")
    ap.add_argument("--chunks-out", type=Path, default=ROOT / "eval" / "data" / "new_chunks.jsonl")
    ap.add_argument("--summary-out", type=Path, help="write {'added': [...], 'failed': [...]} here")
    args = ap.parse_args()

    # same splitter as index_paper, so local chunk ids match the stored ones
    sys.path.insert(0, str(ROOT / "mcp-server"))
    from chunking import split_pdf

    wanted = read_manifest(args.manifest)
    done = read_ingested(args.ingested)
    todo = [p for p in wanted if p["arxiv_id"] not in done]
    print(f"{len(wanted)} papers listed, {len(done)} already ingested, {len(todo)} new")

    args.chunks_out.parent.mkdir(parents=True, exist_ok=True)
    added, failed = [], []
    with args.chunks_out.open("w", encoding="utf-8") as chunks_fh:
        for i, p in enumerate(todo):
            if i:
                time.sleep(ARXIV_PAUSE_S)
            try:
                title = arxiv_title(p["arxiv_id"])
                time.sleep(ARXIV_PAUSE_S)
                pdf = download(p["arxiv_id"])
                name = file_name(p["arxiv_id"], title)
                chunks = split_pdf(pdf, name, p["domain"])
                r = requests.post(f"{args.api}/upload", files={"file": (name, pdf, "application/pdf")},
                                  data={"domain": p["domain"]}, timeout=900)
                if not r.ok:
                    raise RuntimeError(f"upload returned {r.status_code}: {r.text[:300]}")
                indexed = (r.json().get("detail") or {}).get("chunks_indexed")
                if indexed is not None and int(indexed) != len(chunks):
                    # gold chunk ids would point at different text; better to stop here
                    raise RuntimeError(f"server indexed {indexed} chunks, local split gave {len(chunks)}")
            except Exception as e:
                print(f"FAIL {p['arxiv_id']}: {e}")
                failed.append({**p, "error": str(e)[:300]})
                continue

            for c in chunks:
                chunks_fh.write(json.dumps({"filename": name, "domain": p["domain"],
                                            "chunk_id": c.metadata["chunk_id"], "text": c.page_content},
                                           ensure_ascii=False) + "\n")
            record = {**p, "title": title, "filename": name, "chunks": len(chunks),
                      "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            with args.ingested.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            added.append(record)
            print(f"ok   {p['arxiv_id']}  {len(chunks):4d} chunks  {title[:70]}")

    if args.summary_out:
        args.summary_out.write_text(json.dumps({"added": added, "failed": failed}, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(f"added {len(added)}, failed {len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
