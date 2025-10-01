"""Redis-backed online feature store.

Holds per-card running aggregates (transaction count in the last hour, average
amount) that the serving path enriches each incoming transaction with. Updated
as transactions stream in; read on the hot path with a single Redis round-trip.
"""

from __future__ import annotations

import json

import redis

from .config import REDIS_URL


class FeatureStore:
    def __init__(self, url: str = REDIS_URL):
        self.r = redis.Redis.from_url(url, decode_responses=True)

    def ping(self) -> bool:
        try:
            return bool(self.r.ping())
        except redis.RedisError:
            return False

    def key(self, card_id: str) -> str:
        return f"card:{card_id}"

    def get_online(self, card_id: str) -> dict:
        raw = self.r.get(self.key(card_id))
        if raw:
            return json.loads(raw)
        return {"txn_count_1h": 0.0, "avg_amount_24h": 0.0, "n": 0}

    def update(self, card_id: str, amount: float) -> None:
        cur = self.get_online(card_id)
        n = cur.get("n", 0) + 1
        avg = (cur.get("avg_amount_24h", 0.0) * cur.get("n", 0) + amount) / n
        cur = {"txn_count_1h": cur.get("txn_count_1h", 0.0) + 1, "avg_amount_24h": avg, "n": n}
        # TTL so the "1h/24h" windows decay
        self.r.set(self.key(card_id), json.dumps(cur), ex=3600)

    def push_stream(self, txn: dict) -> None:
        self.r.xadd("txn_stream", {"data": json.dumps(txn)}, maxlen=5000, approximate=True)
