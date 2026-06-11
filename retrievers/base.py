"""Retriever abstract base class."""

from abc import ABC, abstractmethod


class BaseRetriever(ABC):
    """可插拔检索器抽象接口。

    所有检索器（Chroma / HTTP）必须实现此接口，
    确保评测逻辑不依赖具体检索实现。
    """

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """检索与 query 最相关的 top_k 条文档。

        Args:
            query: 用户查询文本
            top_k: 返回文档数量

        Returns:
            list[dict]: 检索结果，每个 dict 至少包含:
                - id: 文档唯一标识
                - content: 文档正文
                - score: 相关性分数 (0-1)
        """
        ...
