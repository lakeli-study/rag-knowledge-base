"""Prompt 与生成器模块测试（第 4 天）。"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pytest

import config
from src.generation.generator import Generator
from src.generation.prompt import build_messages, needs_refusal


class TestBuildMessages:
    def test_structure(self):
        messages = build_messages("问题？", "[片段1] 内容")
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_refusal_in_system_prompt(self):
        messages = build_messages("问题？", "内容")
        assert config.REFUSAL_ANSWER in messages[0]["content"]

    def test_hard_constraints(self):
        messages = build_messages("问题？", "内容")
        system = messages[0]["content"]
        assert "只依据" in system
        assert "不要编造" in system
        assert "来源编号" in system

    def test_question_and_context_in_user(self):
        messages = build_messages("RAG 是什么？", "[片段1] 检索增强生成")
        user = messages[1]["content"]
        assert "RAG 是什么？" in user
        assert "[片段1] 检索增强生成" in user


class TestNeedsRefusal:
    def test_empty_context(self):
        assert needs_refusal("")
        assert needs_refusal("   \n")

    def test_nonempty_context(self):
        assert not needs_refusal("有内容")


class TestGeneratorRefusal:
    """无上下文时直接拒答，不调用 LLM。"""

    @pytest.fixture
    def generator(self, monkeypatch):
        monkeypatch.setattr(config, "LLM_BACKEND", "zhipu")
        monkeypatch.setattr(config, "ZHIPUAI_API_KEY", "test-key")
        from unittest.mock import MagicMock, patch
        with patch("zhipuai.ZhipuAI", return_value=MagicMock()):
            return Generator()

    def test_answer_empty_context_refuses(self, generator):
        assert generator.answer("问题？", "") == config.REFUSAL_ANSWER

    def test_answer_with_context_calls_llm(self, generator, monkeypatch):
        from unittest.mock import MagicMock
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "回答 [片段1]"
        generator._client.chat.completions.create = MagicMock(return_value=mock_response)

        result = generator.answer("问题？", "[片段1] 内容")
        assert result == "回答 [片段1]"
        generator._client.chat.completions.create.assert_called_once()


class TestGeneratorBackendValidation:
    def test_unknown_backend(self, monkeypatch):
        monkeypatch.setattr(config, "LLM_BACKEND", "unknown")
        with pytest.raises(ValueError):
            Generator()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
