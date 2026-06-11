"""HTTP-based retriever for connecting to external retrieval services.

对接外部 REST API 检索服务，通过 POST /retrieve 获取检索结果。
"""

from __future__ import annotations

import structlog
import requests

from .base import BaseRetriever

logger = structlog.get_logger(__name__)


class HTTPRetriever(BaseRetriever):
    """通过 HTTP 接口对接外部检索服务。

    Example:
        retriever = HTTPRetriever("http://localhost:8000/retrieve")
        results = retriever.retrieve("怎么申请退款？", top_k=3)
    """

    def __init__(
        self,
        endpoint: str,
        api_key: str | None = None,
        timeout: int = 10,
    ):
        """
        Args:
            endpoint: 检索服务 URL (e.g., http://localhost:8000/retrieve)
            api_key: 可选的 API 认证密钥
            timeout: 请求超时时间 (秒)
        """
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """调用外部检索服务。

        期望的 API 协议:
            POST {endpoint}
            Request:  {"query": "...", "top_k": 3}
            Response: {"results": [{"id": "...", "content": "...", "score": 0.9, ...}]}
        """
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            resp = requests.post(
                self.endpoint,
                json={"query": query, "top_k": top_k},
                headers=headers,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("results", [])

        except requests.exceptions.ConnectionError:
            logger.error(
                "http_retriever.connection_failed",
                endpoint=self.endpoint,
            )
            return []
        except requests.exceptions.Timeout:
            logger.error(
                "http_retriever.timeout",
                endpoint=self.endpoint,
                timeout=self.timeout,
            )
            return []
        except Exception:
            logger.exception("http_retriever.error", endpoint=self.endpoint)
            return []
