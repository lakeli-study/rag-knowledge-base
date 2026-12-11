"""
第 5 天评估相关测试。

覆盖：
- 测试集结构合法（正样本 >= 10，负样本 >= 3 且都有关键词/引用）
- 关键词匹配逻辑
- 检索层评估指标正确性（构造已知向量库）
- 负样本必须拒答（核心回归断言，防幻觉红线）
- 评分函数对幻觉的惩罚
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from evaluation.eval import (  # noqa: E402
    eval_retrieval,
    keyword_in_text,
    load_questions,
    score_of,
)
from src.preprocessing.chunk import chunk_document  # noqa: E402

# 直接基于项目根目录构造路径，避免 tests/ 下残留的旧 config.py 污染 EVALUATION_DIR
QUESTIONS_PATH = ROOT / "evaluation" / "questions.json"


class TestQuestionSet:
    def test_file_valid(self):
        data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        assert "questions" in data and len(data["questions"]) >= 10

    def test_has_enough_negatives(self):
        questions = load_questions(QUESTIONS_PATH)
        negatives = [q for q in questions if q["type"] == "negative"]
        assert len(negatives) >= 3, "评估集必须至少 3 个文档外负样本"

    def test_positives_have_keywords(self):
        questions = load_questions(QUESTIONS_PATH)
        for q in questions:
            if q["type"] == "positive":
                assert q.get("keywords"), f"{q['id']} 缺少关键词"
                assert q.get("reference"), f"{q['id']} 缺少参考答案"

    def test_all_ids_unique(self):
        ids = [q["id"] for q in load_questions(QUESTIONS_PATH)]
        assert len(ids) == len(set(ids))


class TestKeywordMatch:
    def test_hit(self):
        assert keyword_in_text("RAG 即 Retrieval-Augmented Generation", ["检索增强生成", "Retrieval-Augmented"])

    def test_case_insensitive(self):
        assert keyword_in_text("使用 PyPDFLoader 加载", ["pypdfloader"])

    def test_miss(self):
        assert not keyword_in_text("今天的天气晴朗", ["幻觉", "向量"])

    def test_empty_keywords(self):
        assert not keyword_in_text("任意文本", [])


class FakeEmbedder:
    """测试用：把预定义文本映射到固定向量，无需模型。"""

    def __init__(self, mapping: dict[str, list[float]]):
        self.mapping = mapping

    def embed_query(self, query: str):
        import numpy as np
        return np.asarray(self.mapping.get(query, [1.0, 0.0]), dtype=np.float32)


class TestRetrievalEval:
    """用已知的检索结果验证评估指标计算正确。"""

    def _make_cache(self, qid, docs_scores):
        return {qid: [({"text": t, "source": "test"}, s) for t, s in docs_scores]}

    def test_positive_hit_and_coverage(self):
        questions = [{
            "id": "P", "type": "positive", "question": "q",
            "keywords": ["RAG"], "reference": "",
        }]
        cache = self._make_cache("P", [("RAG 是检索增强生成", 0.9)])
        m = eval_retrieval(None, None, questions, top_k=3, threshold=0.3, raw_cache=cache)
        assert m["positive_hit_rate"] == 1.0
        assert m["keyword_coverage"] == 1.0
        assert m["negative_refusal_rate"] == 0.0

    def test_positive_below_threshold_not_hit(self):
        questions = [{
            "id": "P", "type": "positive", "question": "q",
            "keywords": ["RAG"], "reference": "",
        }]
        cache = self._make_cache("P", [("RAG 是检索增强生成", 0.1)])
        m = eval_retrieval(None, None, questions, top_k=3, threshold=0.3, raw_cache=cache)
        assert m["positive_hit_rate"] == 0.0

    def test_negative_refused_when_low_score(self):
        """负样本相似度低于阈值 → 正确拒答，幻觉风险 0。"""
        questions = [{"id": "N", "type": "negative", "question": "天气"}]
        cache = self._make_cache("N", [("RAG 文档片段", 0.15)])
        m = eval_retrieval(None, None, questions, top_k=3, threshold=0.3, raw_cache=cache)
        assert m["negative_refusal_rate"] == 1.0
        assert m["hallucination_risk"] == 0.0

    def test_negative_leak_when_high_score(self):
        """负样本有片段通过阈值 → 幻觉风险。"""
        questions = [{"id": "N", "type": "negative", "question": "天气"}]
        cache = self._make_cache("N", [("RAG 文档片段", 0.8)])
        m = eval_retrieval(None, None, questions, top_k=3, threshold=0.3, raw_cache=cache)
        assert m["negative_refusal_rate"] == 0.0
        assert m["hallucination_risk"] == 1.0

    def test_score_penalizes_hallucination(self):
        clean = {
            "positive_hit_rate": 1.0, "negative_refusal_rate": 1.0,
            "hallucination_risk": 0.0, "keyword_coverage": 1.0,
        }
        risky = {
            "positive_hit_rate": 1.0, "negative_refusal_rate": 0.0,
            "hallucination_risk": 1.0, "keyword_coverage": 1.0,
        }
        assert score_of(clean) > score_of(risky)

    def test_score_rewards_keyword_coverage(self):
        """同等命中/拒答下，关键词覆盖高的组合得分更高。"""
        base = {
            "positive_hit_rate": 1.0, "negative_refusal_rate": 1.0,
            "hallucination_risk": 0.0,
        }
        low = {**base, "keyword_coverage": 0.5}
        high = {**base, "keyword_coverage": 1.0}
        assert score_of(high) > score_of(low)


class TestNegativeRefusal:
    """核心回归：负样本必须拒答（直接用真实 pipeline + dummy 后端）。"""

    def test_negative_questions_refuse(self, monkeypatch):
        import src.pipeline as pipeline_module
        from src.vectorstore.simple_vector_store import SimpleVectorStore

        monkeypatch.setattr(config, "EMBEDDING_BACKEND", "dummy")
        monkeypatch.setattr(config, "LLM_BACKEND", "zhipu")
        monkeypatch.setattr(config, "ZHIPUAI_API_KEY", "test-key")

        embedder = pipeline_module.Embedder(backend="dummy")
        store = SimpleVectorStore()
        records = chunk_document(
            "RAG 通过引入外部知识库让模型先查资料再作答，从而减少幻觉。",
            source="test",
        )
        import numpy as np
        store.add(records, embedder.embed([r["text"] for r in records]))

        # 构造 retriever：阈值设为 1.01，确保任何负样本都无片段通过
        retriever = pipeline_module.Retriever(embedder, store, threshold=1.01)
        from unittest.mock import MagicMock, patch
        with patch("zhipuai.ZhipuAI", return_value=MagicMock()):
            pipe = pipeline_module.RAGPipeline(
                embedder=embedder, store=store,
                generator=pipeline_module.Generator(),
            )
        pipe.retriever = retriever

        negatives = [q for q in load_questions(QUESTIONS_PATH) if q["type"] == "negative"]
        assert len(negatives) >= 3
        for q in negatives:
            assert pipe.ask(q["question"]) == config.REFUSAL_ANSWER, f"负样本未拒答：{q['id']}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
