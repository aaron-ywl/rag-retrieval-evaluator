"""Embedding 缓存，避免重复调用 Embedding API。

存储策略: JSON 文件 (text_hash → embedding)，LRU 淘汰。
适合小规模 (<1000条) 场景，无需外部依赖。
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from collections import OrderedDict


class EmbeddingCache:
    """基于文件的 embedding 缓存，线程安全。

    用法:
        cache = EmbeddingCache("data/embedding_cache.json", max_size=500)
        emb = cache.get("怎么申请退款？")
        if emb is None:
            emb = call_api(...)
            cache.put("怎么申请退款？", emb)
    """

    def __init__(self, cache_path: str = "data/embedding_cache.json", max_size: int = 500):
        self._path = Path(cache_path)
        if not self._path.is_absolute():
            self._path = Path(__file__).parent.parent / cache_path

        self._max_size = max_size
        self._lock = threading.Lock()
        self._store: OrderedDict[str, list[float]] = OrderedDict()
        self._dirty = False

        # 从磁盘加载
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, text: str) -> list[float] | None:
        key = self._hash(text)
        with self._lock:
            emb = self._store.get(key)
            if emb is not None:
                # LRU: 移到末尾
                self._store.move_to_end(key)
                return emb
        return None

    def put(self, text: str, embedding: list[float]) -> None:
        key = self._hash(text)
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = embedding
            self._dirty = True

            # 淘汰最旧的
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

            # 每 10 次写入刷盘一次
            if len(self._store) % 10 == 0:
                self._flush()

    def flush(self) -> None:
        with self._lock:
            self._flush()

    def stats(self) -> dict:
        with self._lock:
            return {
                "size": len(self._store),
                "max_size": self._max_size,
                "path": str(self._path),
            }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._store = OrderedDict(data)
        except Exception:
            self._store = OrderedDict()

    def _flush(self) -> None:
        if not self._dirty:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(list(self._store.items()), f, ensure_ascii=False)
        self._dirty = False


# 全局单例
_cache_instance: EmbeddingCache | None = None


def get_embedding_cache() -> EmbeddingCache:
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = EmbeddingCache()
    return _cache_instance
