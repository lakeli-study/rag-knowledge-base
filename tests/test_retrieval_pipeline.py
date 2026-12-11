"""检索器与流水线测试（第 4 天）。"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pytest

import config
from src.embedding.embedder import Embedder
from src.retrieval.retriever import Retriever
from src.vectorstore.simple_vector_store import SimpleVectorStore


@pytest.fixture
def retriever():
    emb = Embedder(backend="dummy")
    store = SimpleVectorStore()
    docs = [
        {"text": "RAG 通过外部知识库减少幻觉。", "source": "a.txt", "chunk_id": 0},
        {"text": "今天天气不错适合散步。", "source": "b.txt", "chunk_id": 0},
    ]
    store.add(docs, emb.embed([d["text"] for d in docs]))
    return Retriever(emb, store, top_k=2, threshold=0.3)


class TestRetriever:
    def test_retrieve_returns_results(self, retriever):
        results = retriever.retrieve("RAG 如何减少幻觉？")
        assert len(results) > 0
        assert all(score >= 0.3 for _, score in results)

    def test_threshold_filters_low_scores(self, retriever):
        # 阈值设为 1.0，只有完全匹配（或都不匹配）才保留
        retriever.threshold = 1.0
        results = retriever.retrieve("RAG 如何减少幻觉？")
        assert all(score >= 1.0 for _, score in results)

    def test_empty_query(self, retriever):
        assert retriever.retrieve("") == []
        assert retriever.retrieve("   ") == []

    def test_empty_store(self):
        emb = Embedder(backend="dummy")
        assert Retriever(emb, SimpleVectorStore()).retrieve("问题") == []

    def test_build_context(self, retriever):
        results = retriever.retrieve("RAG")
        context = retriever.build_context(results)
        assert "[片段1]" in context
        assert "来源：" in context
        assert "相似度" in context

    def test_build_context_empty(self, retriever):
        assert retriever.build_context([]) == ""

    def test_top_k_limit(self, retriever):
        results = retriever.retrieve("问题")
        assert len(results) <= 2


class TestPipelineRefusal:
    """流水线：无匹配时拒答，不调用 LLM。"""

    def test_no_index_returns_hint(self, monkeypatch, tmp_path):
        import pytest
        import src.pipeline as pipeline_module
        from src.errors import IndexError as IndexCorruptError
        monkeypatch.setattr(config, "VECTOR_STORE_DIR", tmp_path / "nope")
        monkeypatch.setattr(config, "EMBEDDING_BACKEND", "dummy")
        monkeypatch.setattr(config, "LLM_BACKEND", "zhipu")
        monkeypatch.setattr(config, "ZHIPUAI_API_KEY", "test-key")
        from unittest.mock import MagicMock, patch
        with patch("zhipuai.ZhipuAI", return_value=MagicMock()):
            pipeline = pipeline_module.RAGPipeline()
        # 第 6 天：无索引时抛带用户提示的业务异常，由 CLI 统一显示
        with pytest.raises(IndexCorruptError) as exc_info:
            pipeline.ask("任意问题")
        assert "build" in exc_info.value.user_message
        assert "尚未建立" in exc_info.value.user_message

    def test_no_match_refuses(self, monkeypatch, tmp_path):
        """检索结果为空时，直接返回拒答话术（防幻觉核心）。"""
        import src.pipeline as pipeline_module
        from unittest.mock import MagicMock, patch

        monkeypatch.setattr(config, "EMBEDDING_BACKEND", "dummy")
        monkeypatch.setattr(config, "LLM_BACKEND", "zhipu")
        monkeypatch.setattr(config, "ZHIPUAI_API_KEY", "test-key")
        # 指向一个临时空目录，避免依赖磁盘上是否已有索引
        monkeypatch.setattr(config, "VECTOR_STORE_DIR", tmp_path / "empty_store")

        # 注入一个非空 store（len>0），跳过"未建立索引"分支，直接走检索
        fake_store = MagicMock()
        fake_store.__len__ = MagicMock(return_value=1)
        with patch("zhipuai.ZhipuAI", return_value=MagicMock()):
            pipeline = pipeline_module.RAGPipeline(store=fake_store)

        # 注入空检索结果，验证直接拒答
        pipeline.retriever.retrieve = MagicMock(return_value=[])
        assert pipeline.ask("无关问题") == config.REFUSAL_ANSWER


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
