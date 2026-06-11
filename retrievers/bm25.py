"""Pure-Python BM25 scorer for keyword-based retrieval.

公式: BM25(q, d) = Σ IDF(t) * (f(t,d) * (k1+1)) / (f(t,d) + k1*(1-b+b*|d|/avgdl))
"""

from __future__ import annotations

import math
import re
from collections import defaultdict


class BM25Scorer:
    """轻量 BM25 打分器，无外部依赖。

    用法:
        scorer = BM25Scorer()
        scorer.fit(corpus)                # 批量建索引
        scores = scorer.score(query)      # 返回每条文档的 BM25 分数
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._corpus: list[list[str]] = []
        self._doc_len: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}
        self._doc_freq: dict[str, int] = defaultdict(int)
        self._doc_count: int = 0

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """中文+英文混合分词。中文逐字切 2-gram，英文/数字保留原词。"""
        # 提取中文字符做 2-gram
        cjk = "".join(re.findall(r"[一-鿿]", text))
        grams = [cjk[i : i + 2] for i in range(len(cjk) - 1)] if len(cjk) >= 2 else list(cjk)

        # 英文/数字词
        alpha = re.findall(r"[a-zA-Z0-9]+", text)
        tokens = grams + [t.lower() for t in alpha]

        # 去重保留顺序
        seen = set()
        result = []
        for t in tokens:
            if t and t not in seen:
                seen.add(t)
                result.append(t)
        return result

    # ------------------------------------------------------------------
    # Index
    # ------------------------------------------------------------------

    def fit(self, corpus: list[str]) -> None:
        """从语料库建立倒排索引。"""
        self._corpus = [self.tokenize(doc) for doc in corpus]
        self._doc_len = [len(tokens) for tokens in self._corpus]
        self._doc_count = len(corpus)
        self._avgdl = sum(self._doc_len) / max(self._doc_count, 1)

        # 文档频率
        self._doc_freq = defaultdict(int)
        for tokens in self._corpus:
            for token in set(tokens):
                self._doc_freq[token] += 1

        # IDF
        self._idf = {}
        for token, df in self._doc_freq.items():
            self._idf[token] = math.log((self._doc_count - df + 0.5) / (df + 0.5) + 1.0)

    # ------------------------------------------------------------------
    # Score
    # ------------------------------------------------------------------

    def score(self, query: str) -> list[float]:
        """对语料库中每条文档打分，返回分数列表。"""
        query_tokens = self.tokenize(query)
        if not query_tokens or self._doc_count == 0:
            return [0.0] * self._doc_count

        scores = []
        for i, doc_tokens in enumerate(self._corpus):
            if not doc_tokens:
                scores.append(0.0)
                continue

            doc_score = 0.0
            doc_term_freq = defaultdict(int)
            for t in doc_tokens:
                doc_term_freq[t] += 1

            for token in query_tokens:
                idf = self._idf.get(token, 0.0)
                tf = doc_term_freq.get(token, 0)
                if tf == 0:
                    continue
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * self._doc_len[i] / self._avgdl)
                doc_score += idf * numerator / denominator

            scores.append(doc_score)

        return scores

    def score_top_k(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """返回 Top-K 的 (doc_index, score) 列表。"""
        scores = self.score(query)
        indexed = [(i, s) for i, s in enumerate(scores) if s > 0]
        indexed.sort(key=lambda x: x[1], reverse=True)
        return indexed[:top_k]


def normalize_scores(scores: list[float]) -> list[float]:
    """Min-Max 归一化到 [0, 1]。"""
    if not scores:
        return []
    mn, mx = min(scores), max(scores)
    if mx == mn:
        return [1.0 for _ in scores] if mx > 0 else [0.0 for _ in scores]
    return [(s - mn) / (mx - mn) for s in scores]
