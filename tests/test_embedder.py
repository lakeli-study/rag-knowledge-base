"""Embedding 模块测试（第 3 天）—— 使用 dummy 后端，不依赖模型下载。"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pytest

from src.embedding.embedder import Embedder


class TestDummyEmbedder:
    @pytest.fixture
    def embedder(self):
        return Embedder(backend="dummy")

    def test_embed_shape(self, embedder):
        vectors = embedder.embed(["文档一", "文档二", "文档三"])
        assert vectors.shape == (3, 32)

    def test_embed_query_1d(self, embedder):
        vec = embedder.embed_query("查询")
        assert vec.shape == (32,)

    def test_normalized(self, embedder):
        vectors = embedder.embed(["测试文本一", "测试文本二"])
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, 1.0, rtol=1e-5)

    def test_deterministic(self, embedder):
        """相同文本应产出相同向量（哈希后端确定性）。"""
        a = embedder.embed_query("同一句话")
        b = embedder.embed_query("同一句话")
        np.testing.assert_array_equal(a, b)

    def test_different_texts_differ(self, embedder):
        a = embedder.embed_query("大模型技术")
        b = embedder.embed_query("今天天气")
        assert not np.allclose(a, b)

    def test_dimension_property(self, embedder):
        assert embedder.dimension == 32

    def test_empty_list(self, embedder):
        assert embedder.embed([]).shape == (0, 32)


class TestZhipuBackend:
    """智谱后端：只测模型名选择与依赖校验，不实际调用 API。"""

    def test_zhipu_default_model_name(self, monkeypatch):
        """回归测试：zhipu 后端不能被 local 的默认模型名覆盖。"""
        import config
        from unittest.mock import MagicMock, patch

        monkeypatch.setattr(config, "ZHIPUAI_API_KEY", "test-key")
        mock_client = MagicMock()
        with patch("zhipuai.ZhipuAI", return_value=mock_client):
            emb = Embedder(backend="zhipu")
        assert emb.model_name == "embedding-3"
        assert emb.dimension == 1024

    def test_zhipu_missing_key(self, monkeypatch):
        import config
        monkeypatch.setattr(config, "ZHIPUAI_API_KEY", "")
        with pytest.raises(ValueError, match="ZHIPUAI_API_KEY"):
            Embedder(backend="zhipu")


class TestBackendValidation:
    def test_unknown_backend(self):
        with pytest.raises(ValueError):
            Embedder(backend="unknown")

    def test_api_backend_reserved(self):
        with pytest.raises(NotImplementedError):
            Embedder(backend="api")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
