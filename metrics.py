from __future__ import annotations

from prometheus_client import Counter, Histogram

# --- HTTP metrics (auto-instrumented by prometheus-fastapi-instrumentator) ---
# http_request_duration_seconds{method, handler, status} — added automatically

# --- LLM metrics ---
llm_request_duration_seconds = Histogram(
    name="llm_request_duration_seconds",
    documentation="Time spent waiting for the LLM to return a response",
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0],
)

# --- Retrieval metrics ---
retrieval_latency_seconds = Histogram(
    name="retrieval_latency_seconds",
    documentation="FAISS similarity search latency",
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
)

# --- Query-level counters ---
query_count = Counter(
    name="query_total",
    documentation="Total number of /get_answer queries processed",
    labelnames=["status"],  # success | error | timeout
)

retrieved_doc_types_total = Counter(
    name="retrieved_doc_types_total",
    documentation="Count of retrieved document types from FAISS",
    labelnames=["doc_type"],  # text | table | image
)
