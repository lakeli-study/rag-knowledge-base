"""
文本分块模块。

职责：把清洗后的长文本切成带重叠（overlap）的小块，
避免语义在切分处断裂，参数从 config 读取。

复用说明：
    chunk_document() 用 pandas.DataFrame 承载分块结果，并执行
    dropna / str.strip() / char_len >= MIN_CHUNK_LEN 过滤，
    与第 2 周 pandas管理文档原数据.py 的处理方式一致。
"""
from __future__ import annotations

import logging

import pandas as pd

import config

logger = logging.getLogger(__name__)

# 与第 2 周一致：字符数小于此值的块丢弃（噪声片段）
MIN_CHUNK_LEN = 30


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """
    将文本切分为带重叠的块。

    切分策略：优先在窗口末尾附近的段落/句子边界切分，
    避免把一句话从中间截断；找不到边界则按字符位置硬切。

    Args:
        text: 清洗后的完整文本。
        chunk_size: 每块字符数，默认 config.CHUNK_SIZE。
        overlap: 相邻块重叠字符数，默认 config.CHUNK_OVERLAP。

    Returns:
        分块列表，每块是一个字符串。

    Raises:
        ValueError: chunk_size <= overlap 或参数非法。
    """
    chunk_size = config.CHUNK_SIZE if chunk_size is None else chunk_size
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap

    if chunk_size <= 0:
        raise ValueError(f"chunk_size 必须为正整数，当前为 {chunk_size}")
    if overlap < 0:
        raise ValueError(f"overlap 不能为负数，当前为 {overlap}")
    if overlap >= chunk_size:
        raise ValueError(f"overlap 必须小于 chunk_size（{overlap} >= {chunk_size}）")

    if not text or not text.strip():
        return []

    text = text.strip()
    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            # 在窗口后半段寻找自然边界：段落换行 > 句号等标点 > 空格
            search_start = start + chunk_size // 2
            window = text[search_start:end]
            for boundary in ("\n", "。", "！", "？", "；", ". ", "! ", "? ", " "):
                pos = window.rfind(boundary)
                if pos != -1:
                    end = search_start + pos + len(boundary)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        # 下一块从 end - overlap 开始，保证重叠
        start = max(end - overlap, start + 1)

    logger.debug("分块完成：%d 字符 → %d 块", text_len, len(chunks))
    return chunks


def chunk_document(
    text: str,
    source: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[dict]:
    """
    分块并附带来源元数据，供向量库检索后溯源。

    复用第 2 周 DataFrame 过滤套路：dropna + str.strip() != "" + char_len 过滤。

    Args:
        text: 清洗后的文本。
        source: 来源文档名。
        chunk_size: 每块字符数，默认 config.CHUNK_SIZE（第 5 天调优用）。
        overlap: 相邻块重叠字符数，默认 config.CHUNK_OVERLAP。

    Returns:
        列表元素形如 {"text": str, "source": str, "chunk_id": int}。
    """
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return []

    # 第 2 周套路：DataFrame 承载 → char_len → dropna → strip 过滤
    df = pd.DataFrame({"text": chunks})
    df["char_len"] = df["text"].str.len()
    df = df[df["char_len"] >= MIN_CHUNK_LEN]
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    df = df.reset_index(drop=True)

    records = [
        {
            "text": str(row.text),
            "source": source,
            "chunk_id": int(idx),
        }
        for idx, row in df.iterrows()
    ]
    logger.info("文档 %s 分块完成：%d → %d 块（过滤后）", source, len(chunks), len(records))
    return records
