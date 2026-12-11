"""
Embedding 封装模块。

职责：把文本转成向量。支持四种后端：
    - local: sentence-transformers 本地模型（离线可跑，需装 torch）
    - zhipu: 智谱 embedding-3 API（复用第 2 周方案，需 API Key，不依赖 torch）
    - api: 预留接口
    - dummy: 哈希伪向量，仅供单元测试（无需下载模型）

复用说明：
    第 2 周代码 E:/RAG入门.py/embedding调用.py 强调
    「embed_documents（批量文档）与 embed_query（单条查询）必须分开」，
    本模块用 embed() 与 embed_query() 两个方法延续这一区分。
"""
from __future__ import annotations

import hashlib
import logging

import numpy as np

import config
from src.errors import ConfigError, RAGError

logger = logging.getLogger(__name__)


class Embedder:
    """文本向量化器，模型可替换。"""

    def __init__(self, model_name: str | None = None, backend: str | None = None):
        """
        Args:
            model_name: 模型名，默认 config.EMBEDDING_MODEL。
            backend: "local" / "zhipu" / "api" / "dummy"，默认 config.EMBEDDING_BACKEND。
                - local: sentence-transformers 本地模型（需 torch）
                - zhipu: 智谱 embedding-3 API（复用第 2 周方案，需 ZHIPUAI_API_KEY）
                - api: 预留接口（当前抛 NotImplementedError）
                - dummy: 基于哈希的确定性向量，仅供测试，不用于生产
        """
        self.backend = backend or config.EMBEDDING_BACKEND
        # local 用 config 的模型名；zhipu 有自己的默认模型，不能被 local 名覆盖
        default_model = (
            config.EMBEDDING_MODEL if self.backend == "local" else "embedding-3"
        )
        self.model_name = model_name or default_model
        self._model = None
        self._dim: int | None = None
        self._client = None

        if self.backend == "local":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ConfigError(
                    "本地 Embedding 需要 sentence-transformers",
                    "缺少本地向量化依赖，请执行 pip install -r requirements.txt。",
                ) from exc
            logger.info("加载本地 Embedding 模型：%s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            # 新版 sentence-transformers 把该方法改名为 get_embedding_dimension
            if hasattr(self._model, "get_embedding_dimension"):
                self._dim = self._model.get_embedding_dimension()
            else:
                self._dim = self._model.get_sentence_embedding_dimension()

        elif self.backend == "zhipu":
            # 第 2 周方案：智谱 embedding-3 API，不依赖 torch
            api_key = config.ZHIPUAI_API_KEY
            if not api_key:
                raise ConfigError(
                    "zhipu 后端需要 ZHIPUAI_API_KEY",
                    "尚未配置智谱 API Key，请在项目根目录的 .env 中填写 ZHIPUAI_API_KEY。",
                )
            try:
                from zhipuai import ZhipuAI
            except ImportError as exc:
                raise ConfigError(
                    "智谱后端需要 zhipuai",
                    "缺少智谱 SDK，请执行 pip install zhipuai。",
                ) from exc
            self._client = ZhipuAI(api_key=api_key)
            # embedding-3 默认维度 1024，首次 embed 后再校准
            self._dim = 1024
            logger.info("使用智谱 Embedding 后端：%s", self.model_name)

        elif self.backend == "dummy":
            # 测试用：固定 32 维哈希向量，确定性、无需模型
            self._dim = 32
            logger.warning("使用 dummy Embedding 后端（仅供测试，不可用于生产）")

        elif self.backend == "api":
            raise NotImplementedError("api 后端预留接口，尚未实现")

        else:
            raise ValueError(f"未知的 Embedding 后端：{self.backend}")

    def _embed_dummy(self, texts: list[str]) -> np.ndarray:
        """确定性伪向量：把文本哈希映射到 32 维并归一化，仅用于测试。"""
        vectors = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            digest = hashlib.md5(text.encode("utf-8")).digest()
            for j, byte in enumerate(digest):
                vectors[i, j % self._dim] += byte / 255.0
        norm = np.linalg.norm(vectors, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        return vectors / norm

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        批量向量化（对应第 2 周的 embed_documents）。

        Args:
            texts: 文本列表。

        Returns:
            形状为 (n, dim) 的 numpy 数组，已做 L2 归一化。
        """
        if not texts:
            return np.empty((0, self._dim or 0), dtype=np.float32)

        if self.backend == "dummy":
            return self._embed_dummy(texts)

        if self.backend == "zhipu":
            # 智谱 embedding-3：一次最多 64 条，超出分批
            all_vectors: list[list[float]] = []
            for i in range(0, len(texts), 64):
                batch = texts[i:i + 64]
                try:
                    response = self._client.embeddings.create(
                        model=self.model_name,
                        input=batch,
                    )
                except Exception as exc:
                    raise RAGError(
                        f"智谱 Embedding 调用失败：{exc}",
                        "文本向量化服务暂时不可用（网络超时或额度不足），请稍后重试或检查 API 配置。",
                    ) from exc
                all_vectors.extend([item.embedding for item in response.data])
            vectors = np.asarray(all_vectors, dtype=np.float32)
            self._dim = vectors.shape[1]
        else:
            # local 后端：encode 返回的向量已归一化（normalize_embeddings=True）
            vectors = self._model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            vectors = np.asarray(vectors, dtype=np.float32)

        # 统一 L2 归一化，保证余弦相似度计算口径一致
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def embed_query(self, query: str) -> np.ndarray:
        """
        向量化单个查询（对应第 2 周的 embed_query，返回 1D 数组）。

        第 2 周强调：查询必须用专门的 embed_query 方法，
        与批量 embed_documents 的结果口径保持一致。
        """
        return self.embed([query])[0]

    @property
    def dimension(self) -> int:
        """向量维度。"""
        if self._dim is None:
            raise RuntimeError("Embedding 模型未初始化")
        return self._dim
