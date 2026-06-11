"""Chroma 向量检索 + BM25 融合 + Cross-Encoder Reranking。

检索链路:
    1. Query Rewrite (可选): LLM 将口语问题转为检索 query
    2. 双路召回:
       a. 向量路: Embedding → Chroma ANN (cosine) → top-N 候选
       b. BM25 路: 关键词匹配打分
    3. 融合: weighted RRF (向量 alpha * vec_score + (1-alpha) * bm25_score)
    4. 精排: Qwen3-Reranker-8B Cross-Encoder
    5. 返回 Top-K

缓存: embedding 结果写入磁盘，避免重复 API 调用。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import chromadb
import numpy as np
import requests
import structlog
from openai import OpenAI

from .bm25 import BM25Scorer, normalize_scores
from .cache import EmbeddingCache, get_embedding_cache

logger = structlog.get_logger(__name__)


class ChromaRetriever:
    """双路融合检索 + Reranker 精排。

    参数:
        collection_name: Chroma collection 名称
        persist_dir: Chroma 持久化目录
        embedding_model: Embedding 模型名
        rerank_model: Reranker 模型名
        vector_top_k: 向量粗排候选数
        rerank_top_k: 精排后保留数
        rerank_min_score: Reranker 最低分阈值
        fusion_alpha: 融合权重 (0-1), 越高向量权重越大
        query_rewrite: 是否启用 LLM 查询改写
    """

    def __init__(
        self,
        collection_name: str = "customer_service_kb",
        persist_dir: str = "data/chroma",
        embedding_model: str = "Qwen3-Embedding-8B",
        rerank_model: str = "Qwen3-Reranker-8B",
        vector_top_k: int = 10,
        rerank_top_k: int = 3,
        rerank_min_score: float = 0.3,
        fusion_alpha: float = 0.6,
        query_rewrite: bool = False,
    ):
        # -------- 配置 --------
        from pydantic_settings import BaseSettings

        class _Settings(BaseSettings):
            openai_api_key: str = ""
            openai_base_url: str = "https://www.aiping.cn/api/v1"
            openai_model: str = "Qwen3.5-Plus"

            class Config:
                env_file = ".env"
                env_file_encoding = "utf-8"
                extra = "allow"

        settings = _Settings()  # type: ignore[call-arg]

        self._api_key = settings.openai_api_key
        self._base_url = settings.openai_base_url.rstrip("/")
        self._llm_model = settings.openai_model
        self._embedding_model = embedding_model
        self._rerank_model = rerank_model
        self._vector_top_k = vector_top_k
        self._rerank_top_k = rerank_top_k
        self._rerank_min_score = rerank_min_score
        self._fusion_alpha = fusion_alpha
        self._query_rewrite = query_rewrite

        # -------- OpenAI client --------
        self._client = OpenAI(base_url=self._base_url, api_key=self._api_key)

        # -------- Embedding Cache --------
        self._cache: EmbeddingCache = get_embedding_cache()

        # -------- Chroma --------
        persist_path = Path(persist_dir)
        if not persist_path.is_absolute():
            persist_path = Path(__file__).parent.parent / persist_dir

        self._chroma_client = chromadb.PersistentClient(path=str(persist_path))
        self._collection = self._chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # -------- BM25 Index --------
        self._bm25: BM25Scorer | None = None
        self._bm25_corpus: list[str] = []
        self._bm25_doc_ids: list[str] = []
        self._build_bm25_index()

        logger.info(
            "chroma.connected",
            collection=collection_name,
            chroma_count=self._collection.count(),
            bm25_count=len(self._bm25_corpus),
            fusion_alpha=fusion_alpha,
            query_rewrite=query_rewrite,
            cache_size=self._cache.stats()["size"],
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 3, rewrite: bool | None = None) -> list[dict]:
        """检索与 query 最相关的 top_k 条文档。

        Args:
            query: 用户原始问题
            top_k: 返回条数
            rewrite: 是否启用查询改写 (None=使用初始化配置)
        """
        collection_count = self._collection.count()
        if collection_count == 0:
            logger.warning("chroma.empty_collection")
            return []

        # 1. 查询改写 (可选)
        do_rewrite = self._query_rewrite if rewrite is None else rewrite
        search_query = self._rewrite_query(query) if do_rewrite else query
        if do_rewrite and search_query != query:
            logger.info("query.rewritten", original=query[:50], rewritten=search_query[:50])

        # 2. 双路召回 + 融合
        fused = self._fused_retrieval(search_query)
        if not fused:
            return []

        # 3. Reranker 精排
        try:
            return self._rerank(query, fused, top_k)
        except Exception:
            logger.warning("rerank.failed_fallback_to_fusion")
            return self._format_results(fused[:top_k])

    def get_corpus_texts(self) -> list[str]:
        """返回当前 BM25 语料库文本（供外部使用）。"""
        return list(self._bm25_corpus)

    # ------------------------------------------------------------------
    # Query Rewrite
    # ------------------------------------------------------------------

    QUERY_REWRITE_PROMPT = """你是一个搜索引擎查询优化器。将用户的自然语言问题改写为更适合知识库检索的关键词或短句。

规则：
- 提取核心意图和关键词，去掉口语化表达
- 保留数字、时间、金额等精确信息
- 输出长度控制在 15 字以内
- 直接输出改写结果，不要解释

示例：
"怎么申请退款？" → "退款申请流程"
"快递一般几天到？" → "快递配送时效"
"买错了能取消吗？" → "取消订单条件" """

    def _rewrite_query(self, query: str) -> str:
        """用 LLM 改写查询为检索优化的关键词。"""
        try:
            resp = self._client.chat.completions.create(
                model=self._llm_model,
                messages=[
                    {"role": "system", "content": self.QUERY_REWRITE_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=0.1,
                max_tokens=30,
            )
            rewritten = (resp.choices[0].message.content or "").strip()
            if not rewritten or len(rewritten) > 30:
                return query
            return rewritten
        except Exception:
            logger.warning("query.rewrite.failed")
            return query

    # ------------------------------------------------------------------
    # Embedding (with cache)
    # ------------------------------------------------------------------

    def _embed_query(self, text: str) -> list[float]:
        """带缓存的 Embedding 调用。"""
        cached = self._cache.get(text)
        if cached is not None:
            return cached

        extra_body = {
            "provider": {
                "only": [], "order": [], "sort": None,
                "input_price_range": [0, 0], "output_price_range": [],
                "input_length_range": [], "output_length_range": [],
                "throughput_range": [], "latency_range": [],
            },
            "consume_type": "api",
        }
        resp = self._client.embeddings.create(
            model=self._embedding_model,
            input=[text],
            extra_body=extra_body,
        )
        emb = resp.data[0].embedding
        self._cache.put(text, emb)
        return emb

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """批量 Embedding。"""
        embeddings = []
        uncached_texts = []
        uncached_indices = []

        # 先查缓存
        for i, text in enumerate(texts):
            emb = self._cache.get(text)
            if emb is not None:
                embeddings.append(emb)
            else:
                embeddings.append([])  # placeholder
                uncached_texts.append(text)
                uncached_indices.append(i)

        if not uncached_texts:
            return embeddings

        # 批量调 API
        extra_body = {
            "provider": {
                "only": [], "order": [], "sort": None,
                "input_price_range": [0, 0], "output_price_range": [],
                "input_length_range": [], "output_length_range": [],
                "throughput_range": [], "latency_range": [],
            },
            "consume_type": "api",
        }
        resp = self._client.embeddings.create(
            model=self._embedding_model,
            input=uncached_texts,
            extra_body=extra_body,
        )

        for j, item in enumerate(resp.data):
            idx = uncached_indices[j]
            text = uncached_texts[j]
            emb = item.embedding
            embeddings[idx] = emb
            self._cache.put(text, emb)

        return embeddings

    # ------------------------------------------------------------------
    # BM25 Index
    # ------------------------------------------------------------------

    def _build_bm25_index(self) -> None:
        """从 Chroma collection 构建 BM25 索引。"""
        if self._collection.count() == 0:
            return

        result = self._collection.get(include=["documents"])
        if not result["ids"]:
            return

        self._bm25_doc_ids = result["ids"]
        self._bm25_corpus = result["documents"] or []
        self._bm25 = BM25Scorer()
        self._bm25.fit(self._bm25_corpus)

    def refresh_bm25(self) -> None:
        """重建 BM25 索引（collection 更新后调用）。"""
        self._build_bm25_index()

    # ------------------------------------------------------------------
    # Vector Search
    # ------------------------------------------------------------------

    def _vector_search(self, query: str) -> list[dict]:
        """Chroma 向量检索。"""
        query_embedding = self._embed_query(query)
        n_results = min(self._vector_top_k, self._collection.count())

        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        docs = []
        if not result["ids"] or not result["ids"][0]:
            return docs

        for i, doc_id in enumerate(result["ids"][0]):
            content = result["documents"][0][i] if result["documents"] else ""
            metadata = result["metadatas"][0][i] if result["metadatas"] else {}
            distance = result["distances"][0][i] if result["distances"] else 1.0
            similarity = 1.0 - float(distance)

            docs.append({
                "id": doc_id,
                "content": content,
                "score": round(similarity, 6),
                "metadata": metadata,
            })

        return docs

    # ------------------------------------------------------------------
    # BM25 Search
    # ------------------------------------------------------------------

    def _bm25_search(self, query: str) -> dict[str, float]:
        """BM25 检索，返回 {doc_id: score}。"""
        if self._bm25 is None:
            return {}
        scores = self._bm25.score(query)
        return {self._bm25_doc_ids[i]: s for i, s in enumerate(scores) if s > 0}

    # ------------------------------------------------------------------
    # Fusion (weighted sum)
    # ------------------------------------------------------------------

    def _fused_retrieval(self, query: str) -> list[dict]:
        """双路融合检索。

        1. 向量检索 top-N 候选
        2. BM25 检索全量打分
        3. 归一化后加权合并: alpha * vec_norm + (1-alpha) * bm25_norm
        """
        # 向量路
        vec_docs = self._vector_search(query)
        if not vec_docs:
            return []

        # BM25 路
        bm25_scores = self._bm25_search(query)

        # 归一化向量分数
        vec_raw = [d["score"] for d in vec_docs]
        vec_norm = normalize_scores(vec_raw)

        # 获取每条候选的 BM25 分数
        bm25_raw = [bm25_scores.get(d["id"], 0.0) for d in vec_docs]
        bm25_norm = normalize_scores(bm25_raw)

        # 加权合并
        alpha = self._fusion_alpha
        fused_docs = []
        for i, doc in enumerate(vec_docs):
            fused_score = alpha * vec_norm[i] + (1 - alpha) * bm25_norm[i]
            doc["score"] = round(fused_score, 6)
            doc["vec_score"] = round(vec_raw[i], 6)
            doc["bm25_score"] = round(bm25_raw[i], 6)
            fused_docs.append(doc)

        # 按融合分降序
        fused_docs.sort(key=lambda d: d["score"], reverse=True)
        return fused_docs

    # ------------------------------------------------------------------
    # Reranker
    # ------------------------------------------------------------------

    def _rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        """Cross-Encoder 精排。"""
        documents = [c["content"] for c in candidates]

        payload = {
            "model": self._rerank_model,
            "query": query,
            "documents": documents,
            "extra_body": {
                "provider": {
                    "only": [], "order": [], "sort": None,
                    "input_price_range": [0, 0], "output_price_range": [],
                    "input_length_range": [], "output_length_range": [],
                    "throughput_range": [], "latency_range": [],
                },
                "consume_type": "api",
            },
        }

        resp = requests.post(
            f"{self._base_url}/rerank",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        api_results = data.get("results", [])
        api_results.sort(key=lambda r: r.get("relevance_score", 0), reverse=True)

        reranked = []
        for r in api_results:
            idx = r.get("index", -1)
            score = r.get("relevance_score", 0)
            if score < self._rerank_min_score:
                continue
            if 0 <= idx < len(candidates):
                item = {
                    **candidates[idx],
                    "score": round(float(score), 6),
                    "rerank_score": round(float(score), 6),
                }
                reranked.append(item)

        # 不足 top_k 补位
        if len(reranked) < top_k:
            existing_ids = {r["id"] for r in reranked}
            for c in candidates:
                if c["id"] not in existing_ids and len(reranked) < top_k:
                    fb = {**c, "_fallback": True}
                    reranked.append(fb)
                    existing_ids.add(c["id"])

        return self._format_results(reranked[:top_k])

    @staticmethod
    def _format_results(docs: list[dict]) -> list[dict]:
        formatted = []
        for doc in docs:
            metadata = doc.get("metadata", {})
            item = {
                "id": doc.get("id", ""),
                "kb_id": metadata.get("kb_id", ""),
                "title": metadata.get("title", ""),
                "category": metadata.get("category", ""),
                "content": doc.get("content", ""),
                "score": doc.get("score", 0.0),
            }
            # 附带调试信息
            if doc.get("vec_score") is not None:
                item["vec_score"] = doc["vec_score"]
            if doc.get("bm25_score") is not None:
                item["bm25_score"] = doc["bm25_score"]
            formatted.append(item)
        return formatted
