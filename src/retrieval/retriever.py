"""
检索模块。

职责：把用户提问向量化 → 从向量库检索 Top-K → 相似度阈值过滤。
阈值过滤是防幻觉第一道防线：低于阈值的片段直接丢弃，宁可不答。
"""
from __future__ import annotations

import logging

import numpy as np

import config
from src.embedding.embedder import Embedder
from src.vectorstore.simple_vector_store import SimpleVectorStore

logger = logging.getLogger(__name__)

# 提问边界：超过此长度截断，避免超长输入拖慢 embedding 或触发 API 限制
MAX_QUERY_LENGTH = 500


class Retriever:
    """检索器。"""

    def __init__(
        self,
        embedder: Embedder,
        store: SimpleVectorStore,
        top_k: int | None = None,
        threshold: float | None = None,
    ):
        """
        Args:
            embedder: 向量化器。
            store: 向量库。
            top_k: 召回数量，默认 config.TOP_K。
            threshold: 相似度阈值，默认 config.SIMILARITY_THRESHOLD。
        """
        self.embedder = embedder
        self.store = store
        self.top_k = config.TOP_K if top_k is None else top_k
        self.threshold = (
            config.SIMILARITY_THRESHOLD if threshold is None else threshold
        )

    def retrieve(self, query: str) -> list[tuple[dict, float]]:
        """
        检索与提问相关的片段，过滤低相似度结果。

        Args:
            query: 用户提问。

        Returns:
            [(文档元数据, 相似度分数), ...]；无匹配时返回空列表。
        """
        # 边界：空白/纯特殊字符提问直接返回空 → 触发拒答
        if not query or not query.strip():
            logger.info("提问为空，跳过检索")
            return []
        cleaned_query = query.strip()
        # 边界：超长提问截断并告警（不崩溃）
        if len(cleaned_query) > MAX_QUERY_LENGTH:
            logger.warning("提问过长（%d 字符），截断至 %d 字符", len(cleaned_query), MAX_QUERY_LENGTH)
            cleaned_query = cleaned_query[:MAX_QUERY_LENGTH]

        if len(self.store) == 0:
            logger.warning("向量库为空，无法检索")
            return []

        query_vec = self.embedder.embed_query(cleaned_query)
        results = self.store.search(query_vec, top_k=self.top_k)

        # 防幻觉第一道防线：阈值过滤
        filtered = [(doc, score) for doc, score in results if score >= self.threshold]
        logger.info(
            "检索 %d 条，阈值 %.2f 过滤后剩 %d 条",
            len(results), self.threshold, len(filtered),
        )
        return filtered

    def build_context(self, results: list[tuple[dict, float]]) -> str:
        """
        把检索结果拼成 Prompt 上下文，带来源编号供溯源。

        Args:
            results: retrieve() 的返回。

        Returns:
            带编号的上下文字符串；无结果返回空串（触发拒答）。
        """
        if not results:
            return ""

        lines = []
        for idx, (doc, score) in enumerate(results, start=1):
            source = doc.get("source", "未知文档")
            chunk_id = doc.get("chunk_id", "?")
            lines.append(
                f"[片段{idx}] 来源：{source}（块{chunk_id}，相似度{score:.3f}）\n"
                f"{doc.get('text', '')}"
            )
        return "\n\n".join(lines)
