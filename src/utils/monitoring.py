"""Prometheus metrics for monitoring."""

from prometheus_client import Counter, Histogram, Gauge

# Serving metrics
RECOMMENDATION_LATENCY = Histogram(
    "recommendation_latency_seconds",
    "End-to-end recommendation latency",
    buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
)

RETRIEVAL_LATENCY = Histogram(
    "retrieval_latency_seconds",
    "Retrieval stage latency",
    buckets=[0.005, 0.01, 0.02, 0.05, 0.1],
)

RANKING_LATENCY = Histogram(
    "ranking_latency_seconds",
    "Ranking stage latency",
    buckets=[0.01, 0.02, 0.05, 0.1, 0.2],
)

REQUESTS_TOTAL = Counter(
    "recommendation_requests_total",
    "Total recommendation requests",
    ["status"],
)

CACHE_HITS = Counter(
    "cache_hits_total",
    "Cache hits",
    ["cache_layer"],
)

ACTIVE_USERS = Gauge(
    "active_users",
    "Currently active users in the system",
)
