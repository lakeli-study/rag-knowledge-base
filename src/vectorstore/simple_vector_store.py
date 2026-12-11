"""
自研简易向量库。

不用 Chroma/FAISS，用 NumPy 矩阵 + 余弦相似度手写，
作品集要体现底层原理。支持入库、检索、落盘、加载。

复用说明：
    search() 的余弦相似度算法复用自第 2 周
    E:/RAG入门.py/相似度的计算与检索.py：
        点积 dot_product = query @ doc_vectors.T
        模长 norm = np.linalg.norm(...)
        相似度 similarity = dot_product / (query_norm * doc_norm)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from src.errors import IndexError as IndexCorruptError

logger = logging.getLogger(__name__)

VECTORS_FILENAME = "vectors.npy"
DOCUMENTS_FILENAME = "documents.json"


class SimpleVectorStore:
    """基于 NumPy 的简易向量库。"""

    def __init__(self):
        self.vectors: np.ndarray | None = None   # 形状 (n, dim)
        self.documents: list[dict] = []          # 与 vectors 一一对应的元数据

    def add(self, documents: list[dict], vectors: np.ndarray) -> None:
        """
        入库：文档元数据 + 向量。

        Args:
            documents: 列表元素形如 {"text": str, "source": str, "chunk_id": int}。
            vectors: 形状 (n, dim) 的 numpy 数组，n 与 documents 长度一致。

        Raises:
            ValueError: 数量不匹配。
        """
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError(f"vectors 必须是二维矩阵 (n, dim)，当前形状 {vectors.shape}")
        if len(documents) != vectors.shape[0]:
            raise ValueError(
                f"文档数量 ({len(documents)}) 与向量数量 ({vectors.shape[0]}) 不匹配"
            )

        if self.vectors is None:
            self.vectors = vectors
        else:
            if self.vectors.shape[1] != vectors.shape[1]:
                raise ValueError(
                    f"向量维度不一致：已有 {self.vectors.shape[1]}，新增 {vectors.shape[1]}"
                )
            self.vectors = np.vstack([self.vectors, vectors])
        self.documents.extend(documents)
        logger.info("入库 %d 条，当前共 %d 条", len(documents), len(self))

    @staticmethod
    def _cosine_similarity(query_vec: np.ndarray, doc_vectors: np.ndarray) -> np.ndarray:
        """
        余弦相似度（复用第 2 周算法）：点积 / (查询模长 × 文档模长)。

        Args:
            query_vec: 形状 (dim,)。
            doc_vectors: 形状 (n, dim)。

        Returns:
            形状 (n,) 的相似度数组。
        """
        query_vec = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        dot_product = np.dot(doc_vectors, query_vec)          # 等价于 query @ doc_vectors.T
        query_norm = np.linalg.norm(query_vec)
        doc_norm = np.linalg.norm(doc_vectors, axis=1)
        denominator = query_norm * doc_norm
        # 零向量保护：模长为 0 时避免除零
        denominator[denominator == 0] = 1e-10
        return dot_product / denominator

    def search(self, query_vec: np.ndarray, top_k: int = 3) -> list[tuple[dict, float]]:
        """
        余弦相似度检索。

        Args:
            query_vec: 形状 (dim,) 的查询向量。
            top_k: 返回最相似的 k 条。

        Returns:
            [(文档元数据, 相似度分数), ...]，按相似度降序。
        """
        if self.vectors is None or len(self.documents) == 0:
            return []

        if top_k <= 0:
            raise ValueError(f"top_k 必须为正整数，当前为 {top_k}")

        similarities = self._cosine_similarity(query_vec, self.vectors)
        # argsort 降序取前 top_k
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [
            (self.documents[int(i)], float(similarities[i]))
            for i in top_indices
        ]

    def save(self, directory: str | Path) -> None:
        """
        持久化：向量存 .npy，元数据存 json。

        Args:
            directory: 输出目录。
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        if self.vectors is None:
            raise RuntimeError("向量库为空，无法保存")

        np.save(directory / VECTORS_FILENAME, self.vectors)
        (directory / DOCUMENTS_FILENAME).write_text(
            json.dumps(self.documents, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("向量库已保存至 %s（%d 条）", directory, len(self))

    def load(self, directory: str | Path) -> None:
        """
        从磁盘加载向量库。

        Args:
            directory: 向量库目录。

        Raises:
            FileNotFoundError: 文件不存在。
        """
        directory = Path(directory)
        vectors_path = directory / VECTORS_FILENAME
        documents_path = directory / DOCUMENTS_FILENAME

        if not directory.exists():
            raise IndexCorruptError(
                f"向量库目录不存在：{directory}",
                "尚未建立索引，请先运行 python main.py build 建立向量库。",
            )
        if not vectors_path.exists() or not documents_path.exists():
            raise IndexCorruptError(
                f"向量库文件不完整：{directory}",
                "索引文件不完整，请运行 python main.py build 重新建立索引。",
            )

        try:
            self.vectors = np.load(vectors_path, allow_pickle=False)
        except Exception as exc:
            raise IndexCorruptError(
                f"向量文件读取失败 {vectors_path}：{exc}",
                "索引向量文件已损坏，请运行 python main.py build 重新建立索引。",
            ) from exc
        try:
            self.documents = json.loads(documents_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise IndexCorruptError(
                f"元数据文件读取失败 {documents_path}：{exc}",
                "索引元数据文件已损坏，请运行 python main.py build 重新建立索引。",
            ) from exc
        if len(self.documents) != self.vectors.shape[0]:
            raise IndexCorruptError(
                "加载的向量与元数据数量不一致",
                "索引文件内容不一致，请运行 python main.py build 重新建立索引。",
            )
        if len(self.documents) == 0:
            raise IndexCorruptError(
                "向量库为空",
                "索引是空的，请运行 python main.py build 重新建立索引。",
            )
        logger.info("向量库已从 %s 加载（%d 条）", directory, len(self))

    def __len__(self) -> int:
        """已入库的文档数量。"""
        return len(self.documents)
