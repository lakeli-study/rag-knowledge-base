"""
统一异常体系（第 6 天）。

目标：所有可预期的失败都有「用户能看懂的提示」和「开发者能定位的日志」，
CLI 层统一捕获，禁止把裸 traceback 抛给终端用户。

设计要点：
    RAGError 是所有业务异常的基类，携带 user_message（用户友好提示）。
    各子类同时继承对应的 Python 内置异常，保持向后兼容——
    旧代码/旧测试里 pytest.raises(ValueError / FileNotFoundError) 仍然成立。
"""
from __future__ import annotations


class RAGError(Exception):
    """业务异常基类。user_message 是给终端用户看的清晰提示。"""

    def __init__(self, message: str, user_message: str | None = None):
        super().__init__(message)
        self.detail = message                       # 开发者日志用（含技术细节）
        self.user_message = user_message or message  # 用户提示（简洁友好）

    def __str__(self) -> str:
        return self.user_message


class DocumentError(RAGError, ValueError, FileNotFoundError):
    """
    文档不存在、为空、格式不支持、损坏、编码失败等。

    同时继承 ValueError 与 FileNotFoundError 保持向后兼容：
    调用方按 ValueError 捕获旧代码不会失效。
    """

    pass


class IndexError(RAGError, ValueError, FileNotFoundError):
    """向量库未建立、文件损坏、内容为空等。兼顾旧的 ValueError/FileNotFoundError 捕获。"""
    pass


class ConfigError(RAGError, ValueError):
    """配置缺失或非法（如未填 API Key）。兼顾旧的 ValueError 捕获。"""
    pass


class GenerationError(RAGError, RuntimeError):
    """LLM 调用超时或接口报错。兼顾旧的 RuntimeError 捕获。"""
    pass
