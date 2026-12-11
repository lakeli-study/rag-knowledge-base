"""
测试占位。

第 2-6 天依次补充：
- test_clean.py      文档清洗与分块
- test_chunk.py
- test_vectorstore.py 入库 / 检索 / save-load
- test_retrieval.py  阈值过滤
- test_qa.py         端到端问答 + 负样本拒答（防幻觉）

本文件仅保证第 1 天 pytest 可运行。
"""


def test_project_skeleton_ready():
    """第 1 天验收：项目骨架文件齐全。"""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    required = [
        "config.py", "main.py", "requirements.txt", "README.md",
        "src/preprocessing/clean.py", "src/preprocessing/chunk.py",
        "src/embedding/embedder.py", "src/vectorstore/simple_vector_store.py",
        "src/retrieval/retriever.py", "src/generation/prompt.py",
        "src/generation/generator.py", "src/pipeline.py",
    ]
    for rel in required:
        assert (root / rel).exists(), f"缺少骨架文件：{rel}"
