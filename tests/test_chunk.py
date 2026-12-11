"""文本分块模块测试（第 2 天）。"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pytest

import config
from src.preprocessing.chunk import MIN_CHUNK_LEN, chunk_document, chunk_text


class TestChunkText:
    def test_basic_chunking(self):
        text = "甲" * 100
        chunks = chunk_text(text, chunk_size=30, overlap=10)
        assert len(chunks) > 1
        assert all(len(c) <= 30 for c in chunks)
        assert "".join(chunks).count("甲") >= 100  # 有重叠，总量 >= 原文

    def test_overlap_exists(self):
        text = "ABCDEFGHIJ" * 10
        chunks = chunk_text(text, chunk_size=20, overlap=5)
        assert len(chunks) >= 2
        # 第二块开头应包含第一块结尾的部分内容
        assert chunks[1][:5] in chunks[0][-10:]

    def test_default_params_from_config(self):
        text = "测试内容。" * 200
        chunks = chunk_text(text)
        assert all(len(c) <= config.CHUNK_SIZE for c in chunks)

    def test_invalid_params(self):
        with pytest.raises(ValueError):
            chunk_text("abc", chunk_size=10, overlap=10)
        with pytest.raises(ValueError):
            chunk_text("abc", chunk_size=0)
        with pytest.raises(ValueError):
            chunk_text("abc", chunk_size=10, overlap=-1)

    def test_empty_text(self):
        assert chunk_text("") == []
        assert chunk_text("   \n") == []

    def test_prefer_sentence_boundary(self):
        text = "第一句话结束了。第二句话也结束了。第三句话。"
        chunks = chunk_text(text, chunk_size=12, overlap=2)
        # 尽量不在"。"前硬切（允许最后一块例外）
        for c in chunks[:-1]:
            assert not c.startswith("话")


class TestChunkDocument:
    def test_metadata(self):
        text = "这是一段足够长的测试文本内容。" * 10
        records = chunk_document(text, source="test.txt")
        assert len(records) > 0
        for i, rec in enumerate(records):
            assert rec["source"] == "test.txt"
            assert rec["chunk_id"] == i
            assert "text" in rec

    def test_char_len_filter(self):
        """复用第 2 周：char_len < 30 的短块被过滤。"""
        text = "短句。" + "这是一段足够长的测试文本内容，用于验证字符长度过滤是否生效。" * 5
        records = chunk_document(text, source="x.txt")
        assert all(len(r["text"]) >= MIN_CHUNK_LEN for r in records)

    def test_no_chunks_for_empty(self):
        assert chunk_document("", "empty.txt") == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
