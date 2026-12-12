"""Bounded HTTP benchmark. A live endpoint can incur model charges."""
import argparse
import asyncio
import json
import math
import time
from collections import Counter

import httpx


def percentile(values, p):
    return round(sorted(values)[math.ceil(len(values) * p / 100) - 1], 2) if values else None


async def benchmark(url, count, concurrency, query):
    timings, errors = [], Counter()
    remaining = iter(range(count))
    async with httpx.AsyncClient(timeout=130, limits=httpx.Limits(max_connections=concurrency)) as client:
        async def worker():
            for _ in remaining:
                start = time.perf_counter()
                try:
                    response = await client.post(url, json={"query": query})
                    if response.status_code != 200:
                        errors[str(response.status_code)] += 1
                    elif not response.json().get("answer"):
                        errors["empty"] += 1
                    else:
                        timings.append((time.perf_counter() - start) * 1000)
                except (httpx.HTTPError, ValueError, AttributeError) as exc:
                    errors[type(exc).__name__] += 1

        started = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        elapsed = time.perf_counter() - started
    return dict(requests=count, concurrency=concurrency, successes=len(timings), errors=dict(errors),
                success_qps=round(len(timings) / elapsed, 2),
                **{f"p{p}_ms": percentile(timings, p) for p in (50, 95, 99)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Full /invoke URL")
    parser.add_argument("-n", type=int, default=10)
    parser.add_argument("-c", type=int, default=2)
    parser.add_argument("--query", default="What is distillation?")
    args = parser.parse_args()
    if not 1 <= args.c <= min(args.n, 64):
        parser.error("Require 1 <= concurrency <= min(n,64)")
    report = asyncio.run(benchmark(args.url, args.n, args.c, args.query))
    print(json.dumps(report))
    raise SystemExit(int(bool(report["errors"])))
