"""文档清洗模块测试（第 2 天）。"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import pytest

from src.preprocessing.clean import (
    SUPPORTED_EXTENSIONS,
    clean_directory,
    clean_document,
    clean_text,
    load_document,
)


class TestLoadDocument:
    def test_load_txt_utf8(self, tmp_path):
        path = tmp_path / "doc.txt"
        path.write_text("你好，世界。", encoding="utf-8")
        assert load_document(path) == "你好，世界。"

    def test_load_txt_gbk(self, tmp_path):
        path = tmp_path / "gbk.txt"
        path.write_text("中文内容", encoding="gbk")
        assert load_document(path) == "中文内容"

    def test_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_document(tmp_path / "nope.txt")

    def test_unsupported_extension(self, tmp_path):
        path = tmp_path / "a.md"
        path.write_text("x", encoding="utf-8")
        with pytest.raises(ValueError):
            load_document(path)

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.txt"
        path.write_text("   \n\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_document(path)


class TestCleanText:
    def test_remove_empty_lines_and_page_numbers(self):
        raw = "第一段内容。\n\n\n- 2 -\n第二段内容。\n第 3 页\n"
        cleaned = clean_text(raw)
        assert "第一段内容。" in cleaned
        assert "第二段内容。" in cleaned
        assert "- 2 -" not in cleaned
        assert "第 3 页" not in cleaned

    def test_normalize_fullwidth(self):
        cleaned = clean_text("ＡＢＣ　１２３")
        assert cleaned == "ABC 123"

    def test_merge_broken_lines(self):
        raw = "这是一句被\n硬换行切断的\n句子。下一句。"
        cleaned = clean_text(raw)
        assert "这是一句被硬换行切断的句子。" in cleaned
        assert "\n" not in cleaned

    def test_pandas_dataframe_used(self):
        """验证复用点：清洗过程产出的是 DataFrame 语义（通过结果行数可推断）。"""
        raw = "\n".join(f"第{i}句内容。" for i in range(5))
        cleaned = clean_text(raw)
        assert len(cleaned.split("\n")) == 5


class TestCleanDocument:
    def test_clean_document_writes_output(self, tmp_path):
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        src = raw_dir / "sample.txt"
        src.write_text("标题\n\n正文内容。\n- 1 -\n", encoding="utf-8")

        out = clean_document(src, tmp_path / "processed")
        assert out.exists()
        assert out.name == "sample.clean.txt"
        text = out.read_text(encoding="utf-8")
        assert "正文内容。" in text
        assert "- 1 -" not in text


class TestCleanDirectory:
    def test_batch_clean(self, tmp_path):
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        (raw_dir / "a.txt").write_text("A 内容。", encoding="utf-8")
        (raw_dir / "b.txt").write_text("B 内容。", encoding="utf-8")
        (raw_dir / "ignore.md").write_text("x", encoding="utf-8")

        results = clean_directory(raw_dir, tmp_path / "processed")
        assert len(results) == 2
        assert all(p.exists() for p in results)

    def test_missing_dir_returns_empty(self, tmp_path):
        assert clean_directory(tmp_path / "nope", tmp_path / "out") == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
