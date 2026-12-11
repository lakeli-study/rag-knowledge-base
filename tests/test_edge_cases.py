"""
第 6 天：Bug 修复与边界情况测试。

覆盖 agent.md 第 6 天清单：
1. 文档不存在 / 路径错误 / 空文件 / 编码异常 / 损坏文件
2. 文档无匹配片段 → 拒答不崩溃
3. 空提问 / 纯特殊字符 / 超长提问
4. 向量库未建立 / 文件损坏 → 友好提示
5. LLM 超时 / 接口报错 → 捕获为可读提示
6. CLI 层不抛裸 traceback
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.errors import (  # noqa: E402
    ConfigError,
    DocumentError,
    GenerationError,
    IndexError as IndexCorruptError,
)
from src.preprocessing.clean import (  # noqa: E402
    clean_directory,
    clean_document,
    load_document,
)
from src.retrieval.retriever import MAX_QUERY_LENGTH, Retriever  # noqa: E402
from src.vectorstore.simple_vector_store import SimpleVectorStore  # noqa: E402


class DummyEmbedder:
    """测试用：确定性向量，无需模型。"""

    def embed_query(self, query: str):
        return np.asarray([1.0, 0.0], dtype=np.float32)

    def embed(self, texts: list[str]):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


# ---------- 1. 文档类边界 ----------
class TestDocumentEdges:
    def test_file_not_found_has_friendly_message(self, tmp_path):
        with pytest.raises(DocumentError) as exc:
            load_document(tmp_path / "不存在的文档.pdf")
        assert "找不到" in exc.value.user_message

    def test_path_is_directory(self, tmp_path):
        with pytest.raises(DocumentError) as exc:
            load_document(tmp_path)
        assert "不是文件" in exc.value.user_message

    def test_unsupported_extension(self, tmp_path):
        p = tmp_path / "a.md"
        p.write_text("# hi", encoding="utf-8")
        with pytest.raises(DocumentError) as exc:
            load_document(p)
        assert "不支持" in exc.value.user_message

    def test_empty_file(self, tmp_path):
        p = tmp_path / "empty.txt"
        p.write_bytes(b"")
        with pytest.raises(DocumentError) as exc:
            load_document(p)
        assert "空文件" in exc.value.user_message

    def test_whitespace_only_file(self, tmp_path):
        p = tmp_path / "blank.txt"
        p.write_text("  \n\t \n", encoding="utf-8")
        with pytest.raises(DocumentError) as exc:
            load_document(p)
        assert "可读文字" in exc.value.user_message

    def test_bad_encoding_has_friendly_message(self, tmp_path):
        # 写入 UTF-16 编码，utf-8/gbk 都无法解码
        p = tmp_path / "weird.txt"
        p.write_bytes("你好世界".encode("utf-16"))
        with pytest.raises(DocumentError) as exc:
            load_document(p)
        assert "编码" in exc.value.user_message

    def test_corrupted_pdf_has_friendly_message(self, tmp_path):
        p = tmp_path / "broken.pdf"
        p.write_bytes(b"%PDF-1.4 this is not a valid pdf")
        with pytest.raises(DocumentError) as exc:
            load_document(p)
        assert "PDF" in exc.value.user_message or "文档" in exc.value.user_message

    def test_clean_directory_input_is_file(self, tmp_path):
        p = tmp_path / "afile.txt"
        p.write_text("hello", encoding="utf-8")
        with pytest.raises(DocumentError) as exc:
            clean_directory(input_dir=p, output_dir=tmp_path / "out")
        assert "不是文件夹" in exc.value.user_message

    def test_clean_directory_missing_returns_empty(self, tmp_path):
        assert clean_directory(input_dir=tmp_path / "不存在") == []

    def test_one_bad_file_does_not_abort_batch(self, tmp_path):
        raw = tmp_path / "raw"
        raw.mkdir()
        (raw / "bad.pdf").write_bytes(b"%PDF broken")
        (raw / "good.txt").write_text("RAG 通过引入外部知识库减少幻觉。", encoding="utf-8")
        results = clean_directory(input_dir=raw, output_dir=tmp_path / "out")
        # 坏文件被跳过，好文件仍被清洗
        assert len(results) == 1
        assert results[0].name == "good.clean.txt"

    def test_backward_compatible_exception_types(self, tmp_path):
        """自定义异常保持向后兼容：旧代码 catch ValueError 仍有效。"""
        with pytest.raises(ValueError):
            load_document(tmp_path / "不存在.txt")
        with pytest.raises(FileNotFoundError):
            load_document(tmp_path / "不存在.txt")


# ---------- 2. 检索类边界 ----------
class TestQueryEdges:
    def _retriever(self, docs: list[dict] | None = None):
        store = SimpleVectorStore()
        if docs:
            store.add(docs, np.asarray([[1.0, 0.0] for _ in docs], dtype=np.float32))
        return Retriever(DummyEmbedder(), store, threshold=0.3)

    def test_empty_query_returns_no_results(self):
        assert self._retriever([{"text": "内容", "source": "x"}]).retrieve("") == []

    def test_whitespace_query_returns_no_results(self):
        assert self._retriever([{"text": "内容"}]).retrieve("   \n\t ") == []

    def test_special_chars_query_does_not_crash(self):
        # 纯标点符号也不应崩溃（走检索→阈值过滤→拒答）
        result = self._retriever([{"text": "内容"}]).retrieve("😀!@#$%^&*()")
        assert isinstance(result, list)

    def test_oversized_query_is_truncated(self):
        r = self._retriever([{"text": "内容"}])
        long_q = "问题" * 1000
        with patch.object(r.embedder, "embed_query", wraps=r.embedder.embed_query) as spy:
            r.retrieve(long_q)
            passed_query = spy.call_args[0][0]
        assert len(passed_query) == MAX_QUERY_LENGTH

    def test_empty_store_returns_no_results(self):
        assert self._retriever().retrieve("任意问题") == []

    def test_no_match_below_threshold(self):
        # 阈值 0.99：相似度 1.0 刚好通过，设 1.01 则无匹配
        store = SimpleVectorStore()
        store.add([{"text": "RAG 文档", "source": "x", "chunk_id": 0}],
                  np.asarray([[1.0, 0.0]], dtype=np.float32))
        r = Retriever(DummyEmbedder(), store, threshold=1.01)
        assert r.retrieve("无关问题") == []


# ---------- 3. 向量库类边界 ----------
class TestIndexEdges:
    def test_load_missing_dir_friendly(self, tmp_path):
        store = SimpleVectorStore()
        with pytest.raises(IndexCorruptError) as exc:
            store.load(tmp_path / "不存在")
        assert "build" in exc.value.user_message

    def test_load_missing_files_friendly(self, tmp_path):
        store = SimpleVectorStore()
        with pytest.raises(IndexCorruptError) as exc:
            store.load(tmp_path)
        assert "不完整" in exc.value.user_message

    def test_load_corrupted_vectors_friendly(self, tmp_path):
        (tmp_path / "vectors.npy").write_bytes(b"not a npy file")
        (tmp_path / "documents.json").write_text("[]", encoding="utf-8")
        store = SimpleVectorStore()
        with pytest.raises(IndexCorruptError) as exc:
            store.load(tmp_path)
        assert "损坏" in exc.value.user_message

    def test_load_corrupted_documents_friendly(self, tmp_path):
        np.save(tmp_path / "vectors.npy", np.asarray([[1.0, 0.0]], dtype=np.float32))
        (tmp_path / "documents.json").write_text("not json{", encoding="utf-8")
        store = SimpleVectorStore()
        with pytest.raises(IndexCorruptError) as exc:
            store.load(tmp_path)
        assert "损坏" in exc.value.user_message

    def test_load_mismatch_count_friendly(self, tmp_path):
        np.save(tmp_path / "vectors.npy", np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
        (tmp_path / "documents.json").write_text('[{"text":"a"}]', encoding="utf-8")
        store = SimpleVectorStore()
        with pytest.raises(IndexCorruptError) as exc:
            store.load(tmp_path)
        assert "不一致" in exc.value.user_message

    def test_load_empty_index_friendly(self, tmp_path):
        np.save(tmp_path / "vectors.npy", np.empty((0, 2), dtype=np.float32))
        (tmp_path / "documents.json").write_text("[]", encoding="utf-8")
        store = SimpleVectorStore()
        with pytest.raises(IndexCorruptError) as exc:
            store.load(tmp_path)
        assert "空" in exc.value.user_message

    def test_add_dimension_mismatch(self):
        store = SimpleVectorStore()
        store.add([{"text": "a"}], np.asarray([[1.0, 0.0]], dtype=np.float32))
        with pytest.raises(ValueError):
            store.add([{"text": "b"}], np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32))

    def test_search_empty_store(self):
        assert SimpleVectorStore().search(np.asarray([1.0]), top_k=3) == []


# ---------- 4. 配置/生成类边界 ----------
class TestConfigAndGenerationEdges:
    def test_missing_api_key_gives_hint(self, monkeypatch):
        from src.embedding.embedder import Embedder
        monkeypatch.setattr(config, "ZHIPUAI_API_KEY", "")
        with pytest.raises(ConfigError) as exc:
            Embedder(backend="zhipu")
        assert ".env" in exc.value.user_message

    def test_unknown_llm_backend_gives_hint(self, monkeypatch):
        from src.generation.generator import Generator
        monkeypatch.setattr(config, "LLM_BACKEND", "unknown")
        with pytest.raises(ConfigError) as exc:
            Generator()
        assert "zhipu" in exc.value.user_message

    def test_llm_timeout_wrapped(self, monkeypatch):
        """LLM 接口抛异常 → 包装成带友好提示的 GenerationError。"""
        from src.generation.generator import Generator
        monkeypatch.setattr(config, "ZHIPUAI_API_KEY", "test-key")
        with patch("zhipuai.ZhipuAI") as mock_cls:
            mock_client = MagicMock()
            mock_client.chat.completions.create.side_effect = TimeoutError("read timeout")
            mock_cls.return_value = mock_client
            gen = Generator(backend="zhipu")
            with pytest.raises(GenerationError) as exc:
                gen.generate([{"role": "user", "content": "hi"}])
        assert "稍后重试" in exc.value.user_message

    def test_llm_api_error_wrapped(self, monkeypatch):
        from src.generation.generator import Generator
        monkeypatch.setattr(config, "ZHIPUAI_API_KEY", "test-key")
        with patch("zhipuai.ZhipuAI") as mock_cls:
            mock_client = MagicMock()
            mock_client.chat.completions.create.side_effect = RuntimeError("429 rate limit")
            mock_cls.return_value = mock_client
            gen = Generator(backend="zhipu")
            with pytest.raises(GenerationError) as exc:
                gen.generate([{"role": "user", "content": "hi"}])
        assert isinstance(exc.value, RuntimeError)  # 向后兼容
        assert "稍后重试" in exc.value.user_message

    def test_embedding_api_error_wrapped(self, monkeypatch):
        from src.embedding.embedder import Embedder
        from src.errors import RAGError
        monkeypatch.setattr(config, "ZHIPUAI_API_KEY", "test-key")
        with patch("zhipuai.ZhipuAI") as mock_cls:
            mock_client = MagicMock()
            mock_client.embeddings.create.side_effect = TimeoutError("timeout")
            mock_cls.return_value = mock_client
            emb = Embedder(backend="zhipu")
            with pytest.raises(RAGError) as exc:
                emb.embed(["测试文本"])
        assert "稍后重试" in exc.value.user_message


# ---------- 5. CLI 层边界 ----------
class TestCLI:
    """CLI 必须捕获异常并给友好提示，不抛裸 traceback。"""

    def test_cli_catches_business_error_no_traceback(self, monkeypatch, capsys):
        """CLI 捕获业务异常，输出用户提示且不打印 traceback。"""
        import main as main_module

        monkeypatch.setattr(main_module, "cmd_ask", lambda args: (_ for _ in ()).throw(
            ConfigError("missing key", "请配置 API Key 后重试")
        ))
        monkeypatch.setattr(sys, "argv", ["main.py", "ask", "问题"])
        with pytest.raises(SystemExit) as exc:
            main_module.main()
        assert exc.value.code == 1
        out = capsys.readouterr().out
        assert "请配置 API Key" in out
        assert "Traceback" not in out

    def test_cli_empty_question_gives_specific_hint(self, monkeypatch, capsys):
        import main as main_module
        monkeypatch.setattr(sys, "argv", ["main.py", "ask", "   "])
        with pytest.raises(SystemExit) as exc:
            main_module.main()
        assert exc.value.code == 1
        out = capsys.readouterr().out
        assert "提问不能为空" in out

    def test_cli_verbose_shows_detail(self, monkeypatch, capsys):
        import main as main_module
        monkeypatch.setattr(
            main_module, "cmd_ask",
            lambda args: (_ for _ in ()).throw(ConfigError("技术细节", "用户提示")),
        )
        monkeypatch.setattr(sys, "argv", ["main.py", "--verbose", "ask", "问题"])
        with pytest.raises(SystemExit):
            main_module.main()
        out = capsys.readouterr().out
        assert "技术细节" in out

    def test_cli_unexpected_error_no_traceback(self, monkeypatch, capsys):
        """兜底分支：未预期异常不得向终端打印堆栈（stdout/stderr 都不行）。"""
        import main as main_module

        monkeypatch.setattr(
            main_module, "cmd_ask",
            lambda args: (_ for _ in ()).throw(RuntimeError("502 Bad Gateway")),
        )
        monkeypatch.setattr(sys, "argv", ["main.py", "ask", "问题"])
        with pytest.raises(SystemExit) as exc:
            main_module.main()
        assert exc.value.code == 1
        captured = capsys.readouterr()
        assert "502 Bad Gateway" in captured.out
        assert "Traceback" not in captured.out
        assert "Traceback" not in captured.err
        assert "--verbose" in captured.out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
