"""
LLM 调用模块。

职责：调用 LLM 生成回答，支持 zhipu / openai 兼容两种后端，
封装超时与异常处理。密钥从环境变量读取，禁止硬编码。

复用说明：
    第 2 周代码 E:/RAG入门.py/RAG基础链路串联.py 用 ChatZhipuAI(model="glm-4-flash")
    做生成。本模块用 zhipuai SDK 直接调用同一模型，去掉 LangChain 依赖。
"""
from __future__ import annotations

import logging

import config
from src.errors import ConfigError, GenerationError
from src.generation.prompt import build_messages, needs_refusal

logger = logging.getLogger(__name__)


class Generator:
    """LLM 生成器。"""

    def __init__(
        self,
        model: str | None = None,
        temperature: float | None = None,
        backend: str | None = None,
    ):
        """
        Args:
            model: 模型名。zhipu 默认 glm-4-flash，openai 默认 config.LLM_MODEL。
            temperature: 默认 config.LLM_TEMPERATURE（问答场景用 0）。
            backend: "zhipu" / "openai"，默认 config.LLM_BACKEND。
        """
        self.backend = backend or config.LLM_BACKEND
        self.temperature = (
            config.LLM_TEMPERATURE if temperature is None else temperature
        )
        self._client = None

        if self.backend == "zhipu":
            if not config.ZHIPUAI_API_KEY:
                raise ConfigError(
                    "zhipu 后端需要 ZHIPUAI_API_KEY",
                    "尚未配置智谱 API Key，请在 .env 中填写 ZHIPUAI_API_KEY 后再问答。",
                )
            try:
                from zhipuai import ZhipuAI
            except ImportError as exc:
                raise ConfigError(
                    "zhipu 后端需要 zhipuai",
                    "缺少智谱 SDK，请执行 pip install zhipuai。",
                ) from exc
            self.model = model or "glm-4-flash"
            self._client = ZhipuAI(api_key=config.ZHIPUAI_API_KEY)
            logger.info("LLM 后端：zhipu，模型：%s", self.model)

        elif self.backend == "openai":
            if not config.LLM_API_KEY:
                raise ConfigError(
                    "openai 后端需要 LLM_API_KEY",
                    "尚未配置 LLM API Key，请在 .env 中填写 LLM_API_KEY。",
                )
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ConfigError(
                    "openai 后端需要 openai",
                    "缺少 OpenAI SDK，请执行 pip install openai。",
                ) from exc
            self.model = model or config.LLM_MODEL
            self._client = OpenAI(
                api_key=config.LLM_API_KEY,
                base_url=config.LLM_BASE_URL,
                timeout=config.LLM_TIMEOUT,
            )
            logger.info("LLM 后端：openai 兼容，模型：%s", self.model)

        else:
            raise ConfigError(
                f"未知的 LLM 后端：{self.backend}",
                f"不支持的 LLM 后端「{self.backend}」，可选：zhipu / openai。",
            )

    def generate(self, messages: list[dict[str, str]]) -> str:
        """
        调用 LLM 生成回答。

        Args:
            messages: Prompt 消息列表。

        Returns:
            模型回答文本。

        Raises:
            RuntimeError: API 调用失败或超时。
        """
        try:
            if self.backend == "zhipu":
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                )
                return (response.choices[0].message.content or "").strip()

            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
            )
            return (response.choices[0].message.content or "").strip()

        except Exception as exc:
            logger.error("LLM 调用失败：%s", exc)
            raise GenerationError(
                f"LLM 调用失败：{exc}",
                "大模型服务暂时不可用（网络超时、额度不足或服务异常），请稍后重试。",
            ) from exc

    def answer(self, question: str, context: str) -> str:
        """
        高层接口：无上下文直接拒答；否则拼 Prompt + 调用 LLM。

        Args:
            question: 用户提问。
            context: 检索上下文。

        Returns:
            回答文本。
        """
        if needs_refusal(context):
            logger.info("上下文为空，直接返回拒答话术")
            return config.REFUSAL_ANSWER
        return self.generate(build_messages(question, context))
