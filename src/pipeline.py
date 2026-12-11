"""
RAG 流水线编排。

把索引阶段与查询阶段的各模块串起来，对外提供两个高层入口：
- build_index(): 原始文档 → 清洗 → 分块 → 向量化 → 入库落盘
- ask(): 提问 → 向量化 → 检索 → 拼 Prompt → LLM → 带出处回答
"""
from __future__ import annotations

import logging

import config
from src.embedding.embedder import Embedder
from src.generation.generator import Generator
from src.preprocessing.clean import clean_directory
from src.preprocessing.chunk import chunk_document
from src.retrieval.retriever import Retriever
from src.vectorstore.simple_vector_store import SimpleVectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """RAG 流水线。"""

    def __init__(
        self,
        embedder: Embedder | None = None,
        store: SimpleVectorStore | None = None,
        generator: Generator | None = None,
    ):
        """
        初始化各模块。允许注入自定义实例（便于测试），默认按 config 构建。

        Args:
            embedder: 向量化器，默认 Embedder()。
            store: 向量库，默认 SimpleVectorStore()。
            generator: LLM 生成器，默认 Generator()。
        """
        self.embedder = embedder or Embedder()
        self.store = store or SimpleVectorStore()
        self.retriever = Retriever(self.embedder, self.store)
        self.generator = generator or Generator()

    def build_index(self) -> int:
        """
        索引阶段：清洗 data/raw → 分块 → 向量化 → 入库落盘。

        Returns:
            入库的片段数量。
        """
        logger.info("开始建立索引")
        processed = clean_directory()
        if not processed:
            logger.warning("没有找到可处理的文档")

        all_records: list[dict] = []
        for path in processed:
            text = path.read_text(encoding="utf-8")
            all_records.extend(chunk_document(text, source=path.stem.replace(".clean", "")))

        if not all_records:
            logger.warning("没有生成任何分块")
            return 0

        vectors = self.embedder.embed([r["text"] for r in all_records])
        self.store.add(all_records, vectors)
        self.store.save(config.VECTOR_STORE_DIR)
        logger.info("索引建立完成，共 %d 个片段", len(all_records))
        return len(all_records)

    def ask(self, question: str) -> str:
        """
        查询阶段：检索 → 拼 Prompt → LLM → 回答。

        Args:
            question: 用户提问。

        Returns:
            带出处的回答；无匹配时返回固定拒答话术。
        """
        if len(self.store) == 0:
            # 尝试从磁盘加载已建好的索引
            # store.load 在缺失/损坏时抛 IndexCorruptError（带用户提示），
            # 统一由 CLI 层捕获并显示，这里不再吞掉异常返回字符串。
            self.store.load(config.VECTOR_STORE_DIR)

        results = self.retriever.retrieve(question)
        if not results:
            # 无匹配片段：直接拒答（防幻觉，不调用 LLM）
            return config.REFUSAL_ANSWER

        context = self.retriever.build_context(results)
        return self.generator.answer(question, context)
