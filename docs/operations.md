# Upload and retrieval operations

This profile targets the Compose topology with **one Uvicorn process and one MCP tool server** sharing the uploads volume. Keep both at one replica. Locks, the job consumer and cache invalidation are process-local. Rebuild both services and Streamlit together after updating the ai branch.

## Upload paths

- POST /upload preserves the blocking multipart interface. POST /upload/jobs accepts the same file and domain fields and returns HTTP 202 plus a random id. Streamlit polls GET /upload/jobs/{id}. The ID is a bearer capability. Keep these endpoints and metrics on a trusted network.
- The host stages files in 1 MiB blocks, checks the extension, PDF header and readable unencrypted pages, then atomically publishes the SHA-256 filename on the shared volume. MAX_PDF_BYTES defaults to 25 MiB. Also enforce a multipart request limit at the ingress proxy because the framework can spool a request before validation.
- Job records live under the volume's .jobs directory. States are queued, running, done and failed. On restart the worker processes persisted queued jobs and flags interrupted running jobs as failed. Check the index before resubmitting a failed job. INDEX_TIMEOUT_S defaults to 300. A client timeout does not prove that Milvus rolled back. UPLOAD_QUEUE_SIZE defaults to 16 active and waiting submissions per host, then HTTP 429. Preserve the volume across restarts. Monitor disk capacity and archive terminal records and obsolete PDFs during maintenance.
- The server serializes the duplicate check through insert. It checks all ordered text chunks in the same domain using a strong read before embedding. Newly ingested rows in locator-enabled collections record the PDF digest, so an identical file under a new name resolves to its original name. Older rows without digests support same-name checks only. Conflicting or partial rows fail closed. The synchronous route returns 409 for conflicts. No existing rows are deleted or repaired automatically.

## Cache and monitoring

Query vectors use QUERY_CACHE_SIZE=512 and QUERY_CACHE_TTL=900 seconds. Search results use SEARCH_CACHE_SIZE=128 and SEARCH_CACHE_TTL=60 seconds. Set either limit to zero to disable a cache. Identical concurrent misses share one producer. Search keys include query, domain, candidate count, mode and rerank setting. Empty and degraded rankings are not stored. Every insert attempt invalidates the result generation, including pending computations. For external writes restart the MCP server or wait for expiry. The explicit retrieve tool bypasses both caches. Disable caches for cold benchmarks of vector_search.

Scrape /metrics on mcp-host:8000 and mcp-server:9000 inside the Compose network. HTTP headers and SSE completion are measured separately. Use paper_http_requests_total by route and status, paper_http_seconds_bucket, paper_stream_seconds_bucket, paper_stream_errors_total, paper_jobs_waiting, paper_jobs_total, paper_cache_events_total and paper_index_operations_total. Request IDs are in logs and job records, never metric labels.

## Load tests

Install mcp-host/requirements-dev.txt. From the repository root, run the local fixture without keys.

```sh
(cd mcp-host && PYTHONPATH=src python tests/bench_local.py)
```

On the development CPU, 120 HTTP requests with 8 clients and 4 answer slots completed without errors. Successful requests per second were 152.37, with p50 47.40 ms, p95 83.86 ms and p99 93.26 ms. This uses Uvicorn, the real host and a local fake MCP service with a scripted model. It excludes real vector search and model latency.

For an authorized live test, the following sends ten requests and may incur API charges. The script reports successful requests per second, error counts and nearest-rank percentiles of successful HTTP calls. Repeated queries exercise a warm cache.

```sh
python scripts/load_test.py --url http://localhost:8000/invoke -n 10 -c 2
```
