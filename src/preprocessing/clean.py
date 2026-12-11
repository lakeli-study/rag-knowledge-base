"""
文档清洗模块。

职责：读取原始文档（PDF/TXT/DOCX），复用第 2 周 Pandas 清洗逻辑，
输出规范化纯文本，落盘到 data/processed/。

复用说明：
    第 2 周代码 E:/RAG入门.py/pandas管理文档原数据.py 的核心套路是
    「用 pandas.DataFrame 承载文本 → dropna → str.strip() 过滤 → char_len 过滤」。
    本模块沿用这一套路：clean_text() 用 DataFrame 逐行清洗，
    chunk.py 的 chunk_document() 再用 DataFrame 做 char_len 过滤（与第 2 周一致）。
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd
from docx import Document as DocxDocument
from pypdf import PdfReader

import config
from src.errors import DocumentError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

# 页眉页脚 / 纯页码行：整行是数字、罗马数字、"第 X 页"等
_PAGE_NUMBER_PATTERN = re.compile(
    r"^\s*(?:[-—–]?\s*\d+\s*[-—–]?|第\s*\d+\s*页|page\s*\d+)\s*$",
    re.IGNORECASE,
)

# 需要剔除的控制字符（保留换行与制表）
_CONTROL_CHARS_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def load_document(path: str | Path) -> str:
    """
    读取单个原始文档并返回原始文本。

    Args:
        path: 文档路径，支持 .txt / .pdf / .docx。

    Returns:
        文档原始文本。

    Raises:
        DocumentError: 文件不存在、格式不支持、空文件、编码/解析失败。
    """
    path = Path(path)
    if not path.exists():
        raise DocumentError(
            f"文档不存在：{path}",
            f"找不到文档「{path.name}」，请检查文件路径是否正确。",
        )
    if not path.is_file():
        raise DocumentError(
            f"路径不是文件：{path}",
            f"「{path.name}」不是文件，请指定具体的文档文件。",
        )

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = "、".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentError(
            f"不支持的格式：{suffix}",
            f"不支持「{suffix or '无扩展名'}」格式，目前支持：{supported}。",
        )

    # 0 字节文件提前拦截，避免进入解析器抛难懂的错误
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        raise DocumentError(f"无法访问文件 {path}：{exc}", f"无法读取「{path.name}」，请检查文件权限。") from exc
    if file_size == 0:
        raise DocumentError(
            f"文件大小为 0：{path}",
            f"文档「{path.name}」是空文件，没有可读取的内容。",
        )

    if suffix == ".txt":
        # 依次尝试常见编码，兼容 GBK 的中文文本
        text = None
        for encoding in ("utf-8-sig", "utf-8", "gbk"):
            try:
                text = path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise DocumentError(
                f"无法解码文本文件：{path}",
                f"文档「{path.name}」的编码无法识别（已尝试 UTF-8/GBK），请另存为 UTF-8 编码。",
            )

    elif suffix == ".pdf":
        try:
            reader = PdfReader(str(path))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise DocumentError(
                f"PDF 解析失败 {path}：{exc}",
                f"文档「{path.name}」无法解析为 PDF，请确认文件未损坏或未加密。",
            ) from exc

    else:  # .docx
        try:
            doc = DocxDocument(str(path))
            text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
        except Exception as exc:
            raise DocumentError(
                f"DOCX 解析失败 {path}：{exc}",
                f"文档「{path.name}」无法解析为 Word 文档，请确认文件未损坏。",
            ) from exc

    if not text or not text.strip():
        raise DocumentError(
            f"文档为空或无可读文本：{path}",
            f"文档「{path.name}」中没有任何可读文字（可能是扫描版图片，需要 OCR）。",
        )

    logger.info("读取文档 %s，原始字符数 %d", path.name, len(text))
    return text


def _normalize_width(text: str) -> str:
    """全角 ASCII 转半角（FF01-FF5E），全角空格转普通空格。"""
    result = []
    for char in text:
        code = ord(char)
        if 0xFF01 <= code <= 0xFF5E:
            result.append(chr(code - 0xFEE0))
        elif code == 0x3000:
            result.append(" ")
        else:
            result.append(char)
    return "".join(result)


def _merge_broken_lines(df: pd.DataFrame) -> pd.DataFrame:
    """
    合并 PDF 常见的硬换行断句：行尾不是句末标点时，与下一行拼接。
    段落之间的空行已在清洗阶段去除，因此这里按剩余行顺序合并。
    """
    if df.empty:
        return df

    merged: list[str] = []
    buffer = ""

    for line in df["text"].tolist():
        stripped = str(line).strip()
        if not stripped:
            continue
        buffer += stripped
        # 句末标点：认为句子结束，落行
        if stripped[-1] in "。！？!?；;：:）)】》\"'":
            merged.append(buffer)
            buffer = ""

    if buffer:  # 文末剩余内容
        merged.append(buffer)

    return pd.DataFrame({"text": merged})


def clean_text(raw_text: str) -> str:
    """
    用 Pandas 对原始文本做清洗（复用第 2 周 DataFrame 清洗套路）。

    清洗项：去控制字符、去空行、去页眉页脚（纯页码行）、全半角统一、合并断行。

    Args:
        raw_text: 原始文本。

    Returns:
        清洗后的文本（段落以换行分隔）。
    """
    # 第 2 周套路 1：把文本装进 DataFrame
    df = pd.DataFrame({"text": raw_text.splitlines()})

    # 去控制字符 + 全半角统一 + 去首尾空白
    df["text"] = df["text"].map(lambda s: _CONTROL_CHARS_PATTERN.sub("", s))
    df["text"] = df["text"].map(_normalize_width)
    df["text"] = df["text"].str.strip()

    # 第 2 周套路 2：dropna + str.strip() != "" 过滤空行
    df = df.dropna(subset=["text"])
    df = df[df["text"] != ""]

    # 去页眉页脚（纯页码行）
    df = df[~df["text"].map(lambda s: bool(_PAGE_NUMBER_PATTERN.match(s)))]

    # 合并断行，得到段落级文本
    df = _merge_broken_lines(df)
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]

    cleaned = "\n".join(df["text"].tolist())
    logger.info("清洗完成，字符数 %d → %d", len(raw_text), len(cleaned))
    return cleaned


def clean_document(input_path: str | Path, output_dir: str | Path | None = None) -> Path:
    """
    读取 + 清洗单个文档，并将结果落盘。

    Args:
        input_path: 原始文档路径。
        output_dir: 输出目录，默认 config.PROCESSED_DIR。

    Returns:
        清洗后文本的文件路径。
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir) if output_dir else config.PROCESSED_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_text = load_document(input_path)
    cleaned = clean_text(raw_text)

    output_path = output_dir / f"{input_path.stem}.clean.txt"
    output_path.write_text(cleaned, encoding="utf-8")
    logger.info("清洗结果已落盘：%s", output_path)
    return output_path


def clean_directory(
    input_dir: str | Path | None = None, output_dir: str | Path | None = None
) -> list[Path]:
    """
    批量清洗目录下所有支持的文档。

    Args:
        input_dir: 原始文档目录，默认 config.RAW_DIR。
        output_dir: 输出目录，默认 config.PROCESSED_DIR。

    Returns:
        所有清洗后文本的路径列表。
    """
    input_dir = Path(input_dir) if input_dir else config.RAW_DIR
    output_dir = Path(output_dir) if output_dir else config.PROCESSED_DIR

    if not input_dir.exists():
        logger.warning("原始文档目录不存在：%s", input_dir)
        return []
    if not input_dir.is_dir():
        raise DocumentError(
            f"原始文档路径不是目录：{input_dir}",
            f"「{input_dir}」不是文件夹，请检查 raw 文档目录配置。",
        )

    try:
        paths = sorted(
            p for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    except OSError as exc:
        raise DocumentError(
            f"无法读取目录 {input_dir}：{exc}",
            f"无法访问文档目录「{input_dir}」，请检查目录权限。",
        ) from exc
    logger.info("发现 %d 个待清洗文档", len(paths))

    results: list[Path] = []
    for path in paths:
        try:
            results.append(clean_document(path, output_dir))
        except (DocumentError, OSError, ValueError) as exc:
            # 单个坏文件不中断整批：记录日志，跳过它继续处理其他文档
            logger.error("跳过损坏文档 %s：%s", path.name, exc)
            print(f"⚠️ 跳过「{path.name}」：{exc}")

    return results
