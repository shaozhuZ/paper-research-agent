"""Process-local acceleration and serialized indexing for the single-server stack."""
import json
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future

from prometheus_client import Counter

CACHE = Counter("paper_cache_events", "Cache lookups", ["cache", "outcome"])
INDEX = Counter("paper_index_operations", "Index outcomes", ["outcome"])


class Cache:
    """Bounded TTL/LRU with one producer per key and generation."""
    def __init__(self, name, size, ttl):
        if size < 0 or ttl < 0:
            raise ValueError("cache limits must be nonnegative")
        self.name, self.size, self.ttl = name, size, ttl
        self.lock = threading.Lock()
        self.values = OrderedDict()
        self.pending = {}
        self.generation = 0

    def clear(self):
        with self.lock:
            self.generation += 1
            self.values.clear()

    def get(self, key, compute, accept=lambda result: True):
        if not self.size or not self.ttl:
            return compute()
        with self.lock:
            entry = self.values.pop(key, None)
            if entry and entry[0] > time.monotonic():
                self.values[key] = entry
                CACHE.labels(self.name, "hit").inc()
                return entry[1]
            ticket = (self.generation, key)
            future = self.pending.get(ticket)
            leader = future is None
            if leader:
                future = self.pending[ticket] = Future()
        CACHE.labels(self.name, "miss" if leader else "joined").inc()
        if not leader:
            return future.result()
        try:
            value = compute()
            with self.lock:
                if ticket[0] == self.generation and accept(value):
                    self.values[key] = (time.monotonic() + self.ttl, value)
                    while len(self.values) > self.size:
                        self.values.popitem(last=False)
            future.set_result(value)
            return value
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                del self.pending[ticket]


def existing(client, collection, filename, domain, digest, texts, locator):
    """Strong reads detect a completed insert even after a lost acknowledgement."""
    client.load_collection(collection)
    name = json.dumps(filename, ensure_ascii=False)
    match = f"filename == {name}"
    if locator:
        match += f' or locator["sha256"] == "{digest}"'
    rows = client.query(collection, filter=f'domain == "{domain}" and ({match})',
                        output_fields=["filename", "chunk_id", "text"],
                        consistency_level="Strong", limit=len(texts) + 1)
    if not rows:
        return None
    names = {row["filename"] for row in rows}
    ordered = sorted(rows, key=lambda r: r["chunk_id"])
    if len(names) != 1 or [(r["chunk_id"], r["text"]) for r in ordered] != list(enumerate(texts)):
        INDEX.labels("conflict").inc()
        raise ValueError("Index conflict: different or incomplete chunks for this name or PDF")
    INDEX.labels("duplicate").inc()
    return names.pop()
