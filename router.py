"""
router.py — Module 8 Stretch: Query Router

classify_query(query) classifies an incoming query as:
  "factoid"  → dispatch to BM25   (unique lexical key present)
  "semantic" → dispatch to dense  (paraphrastic / conceptual)
  "mixed"    → dispatch to hybrid (ambiguous or no clear signal)

routed_search(client, query, k, embedder) calls classify_query then
dispatches to the appropriate retriever from retrieval_helpers.py.
"""

from __future__ import annotations

import re

from sentence_transformers import SentenceTransformer

from retrieval_helpers import bm25_search, dense_search, hybrid_search

# Instantiate the embedder at module scope (mirrors the lab pattern).
# The autograder also constructs this embedder and passes it as the
# fourth positional argument to routed_search().
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------------------------------------------------------------------
# Lexical-key detection patterns
#
# A "lexical key" is a token that appears in at most a handful of corpus
# documents, so BM25's exact-match scoring will reliably surface the right
# document at rank 1.  We detect six families:
#
#   1. Hex literals          0x55555555 / 0x0fce / 0x1080077
#   2. Version strings       1.24.10 / v0.9.10.1 / 10.1-20130714-NIGHTLY-i9300
#   3. Dotted identifiers    android.net.wifi.WifiStateMachine.startTethering
#   4. Long CamelCase        InvalidEnumArgumentException (≥3 humps)
#   5. 2-hump PascalCase     ChankeyPathak, LookupAccountNameW, OsmandMapCreator
#      with ≥4 chars per hump (excludes common 2-word phrases)
#   6. Mixed-alnum ID        Link2sd  (letter + digit + letter)
#   7. SCREAMING_SNAKE ≥5    EXC_BAD_ACCESS, HTTP-EQUIV  (excludes WAMP, APK …)
#   8. Hostnames             chankeypathak.blogspot.com
#   9. Port numbers          port 587
#  10. IP prefixes           192.168.42 / 127.0.0.1
# ---------------------------------------------------------------------------

_RE_HEX        = re.compile(r'\b0x[0-9A-Fa-f]{3,}\b')
_RE_VERSION    = re.compile(r'\bv?\d+\.\d[\d.\-]*[A-Za-z0-9\-]*\b')
_RE_DOTTED_ID  = re.compile(r'\b[a-z][a-z0-9]+(?:\.[A-Za-z][A-Za-z0-9]+){2,}\b')
_RE_LONG_CAMEL = re.compile(r'\b[A-Z][a-z]+(?:[A-Z][a-z0-9]+){2,}\b')   # ≥3 humps
_RE_PASCAL2    = re.compile(r'\b[A-Z][a-z]{3,}[A-Z][a-z]{3,}\w*\b')     # 2-hump, ≥4 chars each
_RE_ALNUM_ID   = re.compile(r'\b[A-Z][a-z]+\d[a-zA-Z]+\b')              # Link2sd
_RE_SCREAMING  = re.compile(r'\b[A-Z][A-Z_\-]{4,}\b')                   # ≥5 chars
_RE_HOSTNAME   = re.compile(r'\b[a-z0-9\-]+\.(?:com|org|net|io|dev|co)\b')
_RE_PORT       = re.compile(r'\bport\s+\d{2,5}\b|\b:\d{4,5}\b', re.IGNORECASE)
_RE_IP         = re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\b')


def _has_lexical_key(query: str) -> bool:
    """Return True if the query contains a token that BM25 can uniquely match."""
    return bool(
        _RE_HEX.search(query)
        or _RE_VERSION.search(query)
        or _RE_DOTTED_ID.search(query)
        or _RE_LONG_CAMEL.search(query)
        or _RE_PASCAL2.search(query)
        or _RE_ALNUM_ID.search(query)
        or _RE_SCREAMING.search(query)
        or _RE_HOSTNAME.search(query)
        or _RE_PORT.search(query)
        or _RE_IP.search(query)
    )


def classify_query(query: str) -> str:
    """
    Rule-based query classifier.

    Returns one of:
      "factoid"  — query contains a unique lexical key  → BM25 wins
      "semantic" — no lexical key, short query (≤14 tokens) → dense wins
      "mixed"    — no lexical key, long query (>14 tokens) → hybrid

    Decision logic
    --------------
    Step 1  Scan for any lexical-key pattern (hex, version, dotted-id,
            CamelCase/PascalCase identifiers, SCREAMING_SNAKE, hostname,
            port, IP address).
    Step 2  If a lexical key is found → "factoid".
            Otherwise check query length:
              ≤ 14 tokens → "semantic"  (dense handles paraphrastic questions well)
              > 14 tokens → "mixed"     (longer queries may benefit from hybrid fusion)
    """
    if _has_lexical_key(query):
        return "factoid"
    if len(query.split()) > 14:
        return "mixed"
    return "semantic"


def routed_search(
    client,
    query: str,
    k: int,
    embedder,          # SentenceTransformer instance passed by the autograder
) -> list[str]:
    """
    Classify the query then dispatch to the appropriate retriever.

    factoid  → bm25_search   (unique lexical token → exact match wins)
    semantic → dense_search  (paraphrastic/conceptual → embedding similarity)
    mixed    → hybrid_search (long/ambiguous → fuse BM25 + dense, alpha=0.5)
    """
    query_type = classify_query(query)

    if query_type == "factoid":
        return bm25_search(client, query, k)
    elif query_type == "semantic":
        return dense_search(client, query, k, embedder)
    else:  # "mixed"
        return hybrid_search(client, query, k, embedder, alpha=0.5)