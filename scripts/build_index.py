#!/usr/bin/env python3
"""构建 Chroma 向量索引（支持语义分块）。

从 kb_docs_pretty.json 读取知识库文档，
可选按语义边界分块后用 Embedding 模型生成向量，存入 Chroma。

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --kb docs/kb_docs_pretty.json
    python scripts/build_index.py --kb docs/kb_docs_pretty.json --chunk-size 300 --chunk-overlap 50
    python scripts/build_index.py --kb docs/kb_docs_pretty.json --no-chunk   # 不分块
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import structlog
from openai import OpenAI
from pydantic_settings import BaseSettings
import chromadb

logger = structlog.get_logger(__name__)


class Settings(BaseSettings):
    openai_api_key: str = ""
    openai_base_url: str = "https://www.aiping.cn/api/v1"
    embedding_model: str = "Qwen3-Embedding-8B"
    chroma_persist_dir: str = "data/chroma"
    chroma_collection_name: str = "customer_service_kb"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "allow"


# ── 语义分块 ──

def split_sentences(text: str) -> list[str]:
    """按中文标点切句。"""
    sentences = re.split(r"([。！？；\n])", text)
    result = []
    buf = ""
    for part in sentences:
        if part in "。！？；\n":
            buf += part
            if buf.strip():
                result.append(buf.strip())
            buf = ""
        else:
            buf += part
    if buf.strip():
        result.append(buf.strip())
    return result


def chunk_by_semantics(
    text: str,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[str]:
    """按语义边界将长文本切分为重叠 chunk。

    策略:
    1. 先按句子切分
    2. 按 chunk_size 合并句子，overlap 个字符与上一块重叠
    3. 保留原始文档的连贯性
    """
    sentences = split_sentences(text)
    if not sentences:
        return [text]

    chunks = []
    current_chunk = ""
    for sent in sentences:
        # 如果加上这句超出 chunk_size 且当前块非空，保存当前块
        if len(current_chunk) + len(sent) > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())

            # overlap: 保留 current_chunk 尾部作为下一块的起始
            if chunk_overlap > 0 and len(current_chunk) > chunk_overlap:
                current_chunk = current_chunk[-chunk_overlap:] + sent
            else:
                current_chunk = sent
        else:
            current_chunk += sent

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    # 如果没产生任何 chunk，返回原文
    return chunks if chunks else [text]


def chunk_documents(
    docs: list[dict],
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[dict]:
    """对文档列表做语义分块，短文档不分。

    返回扩展后的文档列表，每个 chunk 有独立的 id (原id_chunkN)。
    """
    chunked = []
    for doc in docs:
        content = doc.get("content", "")
        if len(content) <= chunk_size:
            # 短文档不拆分
            chunked.append(doc)
            continue

        chunks = chunk_by_semantics(content, chunk_size, chunk_overlap)
        if len(chunks) <= 1:
            chunked.append(doc)
            continue

        for ci, chunk_text in enumerate(chunks):
            chunk_doc = dict(doc)
            chunk_doc["id"] = f"{doc['id']}_chunk{ci}"
            chunk_doc["content"] = chunk_text
            chunk_doc["_original_id"] = doc["id"]
            chunk_doc["_chunk_index"] = ci
            chunk_doc["_chunk_total"] = len(chunks)
            chunked.append(chunk_doc)

        logger.debug(
            "doc.chunked",
            doc_id=doc.get("id", ""),
            original_len=len(content),
            chunks=len(chunks),
        )

    return chunked


# ── 加载 ──

def load_documents(kb_path: Path) -> list[dict]:
    """加载知识库文档，支持 JSON array 和 JSONL。"""
    with open(kb_path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    if content.startswith("["):
        docs = json.loads(content)
    else:
        docs = []
        for line in content.split("\n"):
            line = line.strip()
            if line:
                docs.append(json.loads(line))

    logger.info("documents.loaded", count=len(docs), path=str(kb_path))
    return docs


# ── 构建 ──

def build_index(
    kb_path: str = "docs/kb_docs_pretty.json",
    collection_name: str = "customer_service_kb",
    persist_dir: str = "data/chroma",
    batch_size: int = 10,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
    no_chunk: bool = False,
) -> None:
    """构建 Chroma 向量索引。"""
    settings = Settings()  # type: ignore[call-arg]

    project_root = Path(__file__).parent.parent
    kb_full = project_root / kb_path if not Path(kb_path).is_absolute() else Path(kb_path)
    persist_full = project_root / persist_dir if not Path(persist_dir).is_absolute() else Path(persist_dir)

    # 加载
    docs = load_documents(kb_full)
    if not docs:
        logger.error("no_documents", path=str(kb_full))
        sys.exit(1)

    # 语义分块
    if no_chunk:
        logger.info("chunk.disabled")
    else:
        original_count = len(docs)
        docs = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        logger.info("chunk.complete", original=original_count, chunked=len(docs),
                     chunk_size=chunk_size, overlap=chunk_overlap)

    # OpenAI Client
    client = OpenAI(base_url=settings.openai_base_url, api_key=settings.openai_api_key)

    # Chroma
    chroma_client = chromadb.PersistentClient(path=str(persist_full))
    try:
        chroma_client.delete_collection(name=collection_name)
        logger.info("collection.deleted", name=collection_name)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    extra_body = {
        "provider": {
            "only": [], "order": [], "sort": None,
            "input_price_range": [0, 0], "output_price_range": [],
            "input_length_range": [], "output_length_range": [],
            "throughput_range": [], "latency_range": [],
        },
        "consume_type": "api",
    }

    total = len(docs)
    for i in range(0, total, batch_size):
        batch = docs[i : i + batch_size]
        contents = [d["content"] for d in batch]
        ids = [d["id"] for d in batch]

        resp = client.embeddings.create(
            model=settings.embedding_model,
            input=contents,
            extra_body=extra_body,
        )
        embeddings = [item.embedding for item in resp.data]

        metadatas = [
            {
                "kb_id": d.get("kb_id", ""),
                "title": d.get("title", ""),
                "category": d.get("category", ""),
            }
            for d in batch
        ]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=contents,
            metadatas=metadatas,
        )

        logger.info("batch.indexed", batch_num=i // batch_size + 1,
                     count=len(batch), progress=f"{min(i + batch_size, total)}/{total}")

    logger.info("index.complete", collection=collection_name,
                 total=collection.count(), persist_dir=str(persist_full))

    # 打印统计
    print(f"\n✅ 索引构建完成!")
    print(f"   Collection: {collection_name}")
    print(f"   原始文档数: {len(load_documents(kb_full))}")
    print(f"   入库向量数: {collection.count()}")
    print(f"   存储路径:   {persist_full}")
    if not no_chunk:
        print(f"   分块策略:   chunk_size={chunk_size}, overlap={chunk_overlap}")
    print(f"   文档列表:")
    for doc in docs:
        tag = f" [chunk{doc.get('_chunk_index', '')}/{doc.get('_chunk_total', '')}]" if doc.get("_chunk_index") is not None else ""
        print(f"     - [{doc.get('kb_id', '')}] {doc.get('title', '')}{tag}")


def main():
    parser = argparse.ArgumentParser(description="构建 Chroma 向量索引")
    parser.add_argument("--kb", default="docs/kb_docs_pretty.json", help="知识库文件路径")
    parser.add_argument("--collection", default="customer_service_kb", help="Chroma collection 名称")
    parser.add_argument("--persist-dir", default="data/chroma", help="Chroma 持久化目录")
    parser.add_argument("--batch-size", type=int, default=10, help="批量 embedding 大小")
    parser.add_argument("--chunk-size", type=int, default=300, help="分块大小（字符数）")
    parser.add_argument("--chunk-overlap", type=int, default=50, help="分块重叠字符数")
    parser.add_argument("--no-chunk", action="store_true", help="禁止分块，整篇入库")
    args = parser.parse_args()

    build_index(
        kb_path=args.kb,
        collection_name=args.collection,
        persist_dir=args.persist_dir,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        no_chunk=args.no_chunk,
    )


if __name__ == "__main__":
    main()
