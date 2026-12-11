"""
项目集中配置。

所有可调参数（chunk 大小、检索阈值、模型名、路径）统一在此定义，
禁止在业务代码中硬编码。环境变量优先于默认值。
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# 加载 .env（若存在）
load_dotenv()

# ===== 路径配置 =====
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"
EVALUATION_DIR = BASE_DIR / "evaluation"

# ===== 分块配置（第 5 天评估调优结果，见 evaluation/report.md）=====
# 网格扫描 60 组：200/30 在中文 embedding 下检索最精准，关键词覆盖率 100%
CHUNK_SIZE = 200          # 每块字符数（调优前 500）
CHUNK_OVERLAP = 30        # 相邻块重叠字符数，避免语义截断（调优前 50）

# ===== 检索配置（第 5 天评估调优）=====
TOP_K = 3                 # 召回片段数量（3 个上下文充分且不过量）
SIMILARITY_THRESHOLD = 0.35  # 相似度阈值：低于此值视为"无匹配片段"（防幻觉第一道防线）
                             # 从 0.30 提升到 0.35：负样本拒答率 75% → 100%，幻觉风险 25% → 0%

# ===== Embedding 配置 =====
# 可选后端：local(sentence-transformers) / zhipu(智谱API) / dummy(测试)
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "local")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# 智谱 Embedding（第 2 周方案，无需 torch，需 API Key）
ZHIPUAI_API_KEY = os.getenv("ZHIPUAI_API_KEY", "")

# ===== LLM 配置 =====
# 后端：zhipu(智谱 glm-4-flash) / openai(OpenAI 兼容接口)
LLM_BACKEND = os.getenv("LLM_BACKEND", "zhipu")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
LLM_TEMPERATURE = 0.0     # 问答场景用 0 降低随机性，进一步抑制幻觉
LLM_TIMEOUT = 60          # 秒

# ===== 固定拒答话术（Prompt 与代码共用，便于测试）=====
REFUSAL_ANSWER = "文档中未找到相关信息，无法回答该问题。"

# ===== 日志配置 =====
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
