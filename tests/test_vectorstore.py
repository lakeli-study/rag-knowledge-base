"""简易向量库测试（第 3 天）。"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pytest

from src.vectorstore.simple_vector_store import SimpleVectorStore


def make_vectors():
    """构造已知方向的单位向量，便于断言相似度排序。"""
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # 文档0：x 方向
    v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)  # 文档1：y 方向
    v3 = np.array([0.9, 0.1, 0.0], dtype=np.float32)  # 文档2：接近 x 方向
    docs = [
        {"text": "A", "source": "a.txt", "chunk_id": 0},
        {"text": "B", "source": "b.txt", "chunk_id": 0},
        {"text": "C", "source": "c.txt", "chunk_id": 0},
    ]
    return docs, np.vstack([v1, v2, v3])


class TestAddAndLen:
    def test_add_and_length(self):
        store = SimpleVectorStore()
        docs, vectors = make_vectors()
        store.add(docs, vectors)
        assert len(store) == 3
        assert store.vectors.shape == (3, 3)

    def test_add_twice(self):
        store = SimpleVectorStore()
        docs, vectors = make_vectors()
        store.add(docs[:2], vectors[:2])
        store.add(docs[2:], vectors[2:])
        assert len(store) == 3

    def test_mismatch_count(self):
        store = SimpleVectorStore()
        with pytest.raises(ValueError):
            store.add([{"text": "A"}], np.zeros((2, 3)))

    def test_dimension_mismatch(self):
        store = SimpleVectorStore()
        store.add([{"text": "A"}], np.zeros((1, 3)))
        with pytest.raises(ValueError):
            store.add([{"text": "B"}], np.zeros((1, 4)))

    def test_invalid_shape(self):
        store = SimpleVectorStore()
        with pytest.raises(ValueError):
            store.add([{"text": "A"}], np.zeros(3))


class TestSearch:
    def test_search_ranking(self):
        """查询 x 方向，最接近的应是文档0（x）和文档2（近似x）。"""
        store = SimpleVectorStore()
        docs, vectors = make_vectors()
        store.add(docs, vectors)

        results = store.search(np.array([1.0, 0.0, 0.0]), top_k=3)
        assert len(results) == 3
        assert results[0][0]["text"] == "A"       # 完全同向
        assert results[0][1] == pytest.approx(1.0)
        assert results[2][0]["text"] == "B"       # 垂直，相似度 0

    def test_similarity_values(self):
        store = SimpleVectorStore()
        docs, vectors = make_vectors()
        store.add(docs, vectors)
        results = store.search(np.array([0.0, 1.0, 0.0]), top_k=3)
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)
        assert scores[0] == pytest.approx(1.0)

    def test_top_k(self):
        store = SimpleVectorStore()
        docs, vectors = make_vectors()
        store.add(docs, vectors)
        assert len(store.search(np.array([1.0, 0.0, 0.0]), top_k=2)) == 2

    def test_empty_store(self):
        store = SimpleVectorStore()
        assert store.search(np.array([1.0, 0.0])) == []

    def test_invalid_top_k(self):
        store = SimpleVectorStore()
        docs, vectors = make_vectors()
        store.add(docs, vectors)
        with pytest.raises(ValueError):
            store.search(np.array([1.0, 0.0, 0.0]), top_k=0)

    def test_zero_vector_no_nan(self):
        """零向量不产生 NaN。"""
        store = SimpleVectorStore()
        docs, vectors = make_vectors()
        store.add(docs, vectors)
        results = store.search(np.zeros(3), top_k=3)
        assert all(np.isfinite(score) for _, score in results)


class TestPersistence:
    def test_save_load_roundtrip(self, tmp_path):
        store = SimpleVectorStore()
        docs, vectors = make_vectors()
        store.add(docs, vectors)
        store.save(tmp_path / "store")

        loaded = SimpleVectorStore()
        loaded.load(tmp_path / "store")

        assert len(loaded) == 3
        assert loaded.documents == docs
        np.testing.assert_array_equal(loaded.vectors, vectors)

    def test_search_after_load(self, tmp_path):
        store = SimpleVectorStore()
        docs, vectors = make_vectors()
        store.add(docs, vectors)
        store.save(tmp_path / "store")

        loaded = SimpleVectorStore()
        loaded.load(tmp_path / "store")
        results = loaded.search(np.array([1.0, 0.0, 0.0]), top_k=1)
        assert results[0][0]["text"] == "A"

    def test_load_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            SimpleVectorStore().load(tmp_path / "nope")

    def test_save_empty(self, tmp_path):
        with pytest.raises(RuntimeError):
            SimpleVectorStore().save(tmp_path / "store")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
