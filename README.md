# RAG 知识库问答系统

> 第 6–7 周核心作品集项目 · **状态：已完成（第 7 周新增 Gradio Web 界面）** · `pytest` 115 passed

一个从零实现的检索增强生成（RAG）问答系统：给它一批文档，系统自动清洗、分块、建向量库；用户提问时检索相关片段拼入 Prompt，由 LLM **仅基于文档内容**作答并给出出处。文档中没有依据的问题会被明确拒答，不会编造。

提供两种使用方式：**命令行**（`main.py`）与 **Gradio 网页界面**（`app.py`，支持可调检索条数、可展开出处、流式打字机输出）。

---

## 一、RAG 原理

RAG（Retrieval-Augmented Generation，检索增强生成）把"模型记住的知识"换成"外部文档里的知识"。系统在回答前先去知识库里查资料，再把查到的片段作为上下文交给 LLM，从而让回答可溯源、可更新、少幻觉。

### 1.1 两阶段流程

```text
【离线：建索引 build —— 文档进库】
data/raw/ 原始文档(PDF/TXT/DOCX)
   │  ① 读取 + Pandas 清洗（去空行/统一编码）
   ▼
data/processed/ 干净文本
   │  ② 分块：chunk_size=200 字符，overlap=30 字符（边界处保留上下文）
   ▼
片段列表（text + source + chunk_id）
   │  ③ Embedding：智谱 embedding-3，每段 → 1024 维向量
   ▼
data/vector_store/（vectors.npy + documents.json 落盘）

【在线：问答 ask —— 带出处作答】
用户提问
   │  ④ 提问 Embedding（同一个模型）
   ▼
向量余弦相似度检索 Top-3
   │  ⑤ 相似度阈值 0.35 过滤：低于阈值的片段直接丢弃
   ▼
有效上下文（带 [片段1] [片段2] 编号）
   │  ⑥ 拼入强约束 Prompt："只依据上下文回答，无依据就固定拒答"
   ▼
LLM（glm-4-flash）
   ▼
带出处的回答 / 固定拒答话术
```

### 1.2 防幻觉三道防线（缺一不可）

| 防线 | 机制 | 实现位置 |
|---|---|---|
| ① 检索阈值 | 相似度低于阈值的片段直接丢弃，宁可不答 | `src/retrieval/retriever.py` |
| ② Prompt 强约束 | 明确"只依据上下文""无依据回答固定拒答话术""附来源编号" | `src/generation/prompt.py` |
| ③ 负样本回归 | 评估集内置文档外问题，断言系统必须拒答 | `evaluation/questions.json` + `tests/test_qa.py` |

> 关键经验：中文场景必须用**中文 embedding**。实测英文模型 `all-MiniLM-L6-v2` 对中文负样本几乎无区分度（拒答率 0%），换成智谱 `embedding-3` 后才具备可区分的语义，再配合阈值调优才达到 100% 拒答。详见 `evaluation/report.md` 第 4b 节。

---

## 二、目录结构

```text
rag-knowledge-base/
├── README.md                      ← 本文件（原理 + 运行方法）
├── agent.md                       ← Agent 执行手册：7 天任务规格与进度
├── app.py                         ← Gradio Web 问答界面（第 7 周新增）
├── assets/                        ← Demo 截图（首页 / 问答结果）
│   ├── demo_home.png
│   └── demo_qa_result.png
├── 文件夹说明.md                   ← E 盘交付目录说明
├── requirements.txt               ← 依赖清单（Python 3.10+，含 gradio）
├── .env.example                   ← 环境变量样例（不含真实密钥）
├── config.py                      ← 集中配置：路径 / chunk / 阈值 / 模型名
├── main.py                        ← CLI 入口（build / ask，--verbose 排错）
├── pytest.ini                     ← pytest 配置（importlib 模式，避免同名包冲突）
├── data/
│   ├── raw/                       ← 原始文档（示例：knowledge.pdf）
│   ├── processed/                 ← 清洗后文本（示例：knowledge.clean.txt）
│   └── vector_store/              ← 向量库落盘（vectors.npy + documents.json）
├── src/
│   ├── preprocessing/
│   │   ├── clean.py               ← TXT/PDF/DOCX 读取 + Pandas 清洗
│   │   └── chunk.py               ← 分块 + overlap（参数可调）
│   ├── embedding/embedder.py      ← Embedding 封装（zhipu/local/dummy）
│   ├── vectorstore/simple_vector_store.py ← 自研 NumPy 向量库（add/search/save/load）
│   ├── retrieval/retriever.py     ← 相似度检索 + 阈值过滤 + 上下文拼接
│   ├── generation/
│   │   ├── prompt.py              ← 防幻觉 Prompt + 拒答话术
│   │   └── generator.py           ← LLM 调用（zhipu/openai 双后端）
│   ├── pipeline.py                ← RAG 编排（build_index / ask）
│   └── errors.py                  ← 统一异常体系（RAGError 及子类）
├── tests/                         ← pytest 测试（115 个用例）
│   ├── test_clean.py / test_chunk.py / test_embedder.py
│   ├── test_vectorstore.py / test_generation.py / test_retrieval_pipeline.py
│   ├── test_qa.py                 ← 评估集回归（含负样本拒答红线）
│   └── test_edge_cases.py         ← 第 6 天边界用例（34 个）
└── evaluation/
    ├── questions.json             ← 14 题测试集（10 正 + 4 负）
    ├── eval.py                    ← 网格扫描 / A-B 对比 / 生成层评估
    └── report.md                  ← 可复现的评估报告
```

---

## 三、环境要求与安装

### 3.1 环境要求

- Python **3.10+**（实测 3.13 可用）
- 一个智谱 API Key（`open.bigmodel.cn`），用于中文 Embedding 与 LLM 问答
- 网络可访问智谱 API；若要用本地 `local` embedding，需额外安装 torch/sentence-transformers

### 3.2 安装步骤

```bash
# 1) 进入项目目录，创建并激活虚拟环境（可选但推荐）
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2) 安装依赖
pip install -r requirements.txt

# 3) 配置环境变量：复制样例并填入真实 Key
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

编辑 `.env`，**至少**配置（本项目的推荐配置）：

```dotenv
EMBEDDING_BACKEND=zhipu
ZHIPUAI_API_KEY=你的智谱APIKey
LLM_BACKEND=zhipu
```

> 重要：`.env.example` 默认 `EMBEDDING_BACKEND=local`，那是英文模型 `all-MiniLM-L6-v2`，中文负样本区分度极差。做中文知识库请改成 `zhipu`。中文场景务必用中文 embedding。

> `.env` 含密钥，已加入 `.gitignore`，**不要提交到版本库**。

### 3.3 建索引 → 问答

```bash
# 1) 把你的文档放进 data/raw/（支持 .txt / .pdf / .docx）

# 2) 建立向量索引（首次必须执行；文档改动后需重新 build）
python main.py build

# 3) 开始问答
python main.py ask "RAG 的全称是什么？"

# 文档外的问题会被明确拒答，不编造：
python main.py ask "北京今天的天气怎么样？"
# → 文档中未找到相关信息，无法回答该问题。

# 排错时查看详细日志
python main.py --verbose ask "你的问题"
```

预期输出示例：

```text
问题：RAG 的全称是什么？
回答：RAG 的全称是 Retrieval-Augmented Generation [片段1]。
```

---

## 3.4 Gradio 网页界面（第 7 周新增）

不想敲命令？用 `app.py` 启动一个可交互的网页版知识库问答：

```bash
# 前置：已完成 .env 配置与 python main.py build（见 3.2 / 3.3）
python app.py
# 浏览器打开 http://127.0.0.1:7860
```

**界面功能**

| 功能 | 说明 |
|---|---|
| 文本提问 | 输入框输入问题，回车或点击「提交问题」 |
| 检索条数可调 | Slider 动态设置 `top_k`（1–9），实时观察召回片段数对答案的影响 |
| 加载提示可见 | 提交后按钮变「⏳ 思考中…」并禁用，配状态文案 + 进度条 |
| 流式打字机输出 | 答案逐 token 生成显示，不卡顿、不自以为死机 |
| 出处可展开溯源 | 每个召回片段以折叠面板展示来源文件、块号、相似度与原文，点击即展开 |

**Demo 截图**

![问答结果](assets/demo_qa_result.png)

> 图中：左侧提问「文本切分时 chunk_size 和 chunk_overlap 的作用」；右侧答案带 `[片段1][片段2]` 编号；下方 3 个出处面板已展开，可看到来源、块号与相似度。检索条数设为 3。

![首页](assets/demo_home.png)

**实现说明**：`app.py` 在应用层编排检索与生成（复用 `src` 的 `retriever` / `prompt` / `generator`），没有改动核心链路模块。流式输出直接调用智谱 SDK 的 `stream=True`，逐 chunk yield 到前端；出处折叠面板用 HTML `<details>` 渲染（`gr.Markdown(sanitize_html=False)`）。

---

## 四、配置说明

所有可调参数集中在 `config.py`，禁止在业务代码里硬编码。环境变量优先于默认值。

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `EMBEDDING_BACKEND` | `local` | `zhipu`（推荐中文）/ `local`（英文模型）/ `dummy`（测试） |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | 仅 `local` 后端生效 |
| `ZHIPUAI_API_KEY` | 空 | `zhipu` embedding 与 LLM 共用 |
| `LLM_BACKEND` | `zhipu` | `zhipu` / `openai`（兼容接口，可指向本地 Ollama） |
| `LLM_MODEL` | `gpt-3.5-turbo` | `openai` 后端模型名；`zhipu` 固定 `glm-4-flash` |
| `LLM_TEMPERATURE` | `0.0` | 问答场景取 0 降低随机性、抑制幻觉 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `200` / `30` | 第 5 天 60 组网格扫描选出的最优值 |
| `TOP_K` | `3` | 召回片段数，3 个上下文充分又不过量 |
| `SIMILARITY_THRESHOLD` | `0.35` | 低于此值视为无匹配（防幻觉第一道防线） |
| `REFUSAL_ANSWER` | 文档中未找到相关信息，无法回答该问题。 | 固定拒答话术，Prompt 与代码共用 |

路径类配置（`BASE_DIR` / `DATA_DIR` / `RAW_DIR` / `PROCESSED_DIR` / `VECTOR_STORE_DIR` / `EVALUATION_DIR`）基于项目根目录自动解析，无需手动修改。

---

## 五、异常处理与边界情况

系统对可预期的失败都给出**用户能看懂的提示**，CLI 层统一捕获，不向终端抛裸 traceback。

统一异常体系在 `src/errors.py`：`RAGError` 及 `DocumentError` / `IndexError` / `ConfigError` / `GenerationError`，并向后兼容 Python 内置的 `ValueError` / `FileNotFoundError` / `RuntimeError`。

已覆盖的边界：

- **文档类**：不存在 / 是目录 / 空文件 / 编码错误 / PDF-DOCX 损坏 / 批量清洗中单个坏文件跳过
- **提问类**：空提问 / 纯特殊字符 / 超长提问（截断 500 字）
- **索引类**：向量库未建立 / 文件损坏 / 数量不一致 / 空库
- **配置类**：未配置 API Key / 未知后端
- **服务类**：LLM 超时 / 接口报错（统一包装为可读提示）

排查细节时加 `--verbose`；普通模式下日志只保留简短提示，不会把堆栈打印到终端。

---

## 六、测试与评估

### 6.1 测试

```bash
python -m pytest -q
# 115 passed（工作区与 E 盘副本均实测通过）
```

覆盖：14 题评估集的负样本拒答回归、34 个边界用例、以及清洗/分块/向量库/检索/生成全链路单元测试。每个测试文件也支持直接运行：`python tests/test_edge_cases.py`。

### 6.2 评估体系

`evaluation/` 提供两层评估 + A/B 对比：

- `questions.json`：14 个问题（10 正样本 + 4 文档外负样本）
- `eval.py`：检索层（离线、网格扫描 60 组参数）+ 生成层（`--llm` 调真实 LLM）+ A/B 对比（`--compare`）
- `report.md`：自动生成的评估报告（调优前后、Top10 参数、逐题回答、A/B 结论）

```bash
python -m evaluation.eval --backend zhipu              # 检索层完整网格扫描 + 生成报告
python -m evaluation.eval --quick --no-report          # 快速对比基线与定稿参数
python -m evaluation.eval --compare --no-report        # A/B 对比中英文 embedding 拒答率
python -m evaluation.eval --backend zhipu --llm        # 加生成层真实 LLM 评估（需 API Key）
```

### 6.3 实测数据

调优前后（`evaluation/report.md`）：

| 指标 | 调优前（基线） | 调优后（定稿） |
|---|---|---|
| chunk_size / overlap | 500 / 50 | **200 / 30** |
| top_k / 阈值 | 3 / 0.30 | 3 / **0.35** |
| 正样本命中率 | 100% | 100% |
| 负样本拒答率 | 75% | **100%** |
| 检索层幻觉风险 | 25% | **0%** |
| 综合评分 | 0.838 | **0.950** |
| 生成层真实拒答 | — | **4/4（100%）** |

Embedding A/B（`--compare` 实测）：

| 后端 | 参数 | 负样本拒答率 | 幻觉风险 |
|---|---|---|---|
| local（英文模型） | 基线 / 调优后 | 0% / 0% | 100% / 100% |
| zhipu（中文模型） | 基线 / 调优后 | 75% / **100%** | 25% / **0%** |

> 结论：换中文 embedding 带来 +75pp 拒答率，再调阈值 +25pp。光调参数救不了英文模型，中文 embedding 是必要条件。

---

## 6.4 干净环境自检记录（2026-12-11 实测）

按本文档从零走一遍，逐步记录实际结果，确保陌生人可复现：

| 步骤 | 命令 / 操作 | 实测结果 |
|---|---|---|
| 依赖安装 | `pip install -r requirements.txt` | 8 个依赖包全部可导入（含 openai）|
| 语法编译 | `python -m compileall config.py main.py src/ evaluation/ tests/` | 全部通过 |
| 配置 | 复制 `.env.example` → `.env`，设 `EMBEDDING_BACKEND=zhipu` + Key | 后端识别为 zhipu，Key 有效 |
| 示例文档 | `data/raw/knowledge.pdf` | 存在 |
| 从零建索引 | 清空 `data/vector_store/` 后 `python main.py build` | ✅ 7 个片段入库 |
| 文档内问答 | `python main.py ask "RAG 的全称是什么？"` | ✅ 带 `[片段1]` 出处 |
| 文档外拒答 | `python main.py ask "北京今天的天气怎么样？"` | ✅ 固定拒答话术 |
| 空提问 | `python main.py ask "   "` | ✅ 友好提示，退出码 1 |
| 回归测试 | `python -m pytest -q` | ✅ 115 passed |
| 评估复现 | `python -m evaluation.eval --quick --no-report` | ✅ 命中 100% / 拒答 100% |

> 自检踩坑：E 盘交付副本最初缺 `.env` 与 `data/raw/knowledge.pdf`，回退到默认 `local` 后端后触发模型下载 502。补齐配置与示例文档后从零 build / ask / pytest 全部通过。**换成中文 zhipu embedding 是关键步骤，不能跳过。**

---

## 七、已知限制与后续改进

### 已知限制

1. **依赖外部 API**：默认使用智谱 embedding 与 LLM，需要 API Key 和网络；离线场景需切换到本地模型。
2. **向量检索是纯 NumPy 实现**：全量线性扫描，适合几百个片段的中小知识库；大规模文档应换 FAISS / Milvus。
3. **不支持多模态与表格**：目前只处理 PDF / TXT / DOCX 的纯文本，扫描版 PDF（图片）需要 OCR，表格结构会被打散。
4. **没有对话记忆**：`ask` 是单轮问答，不维护多轮上下文。
5. **幻觉防护是概率性的**：阈值与 Prompt 能大幅降低但不能数学上保证零幻觉，生产环境需加引用校验与人工抽检。
6. **-index 与文档不同步**：文档改动后必须重新 `build`，否则检索的是旧内容。

### 后续改进

- 接入 FAISS / Chroma 等成熟向量库，支持千万级片段与增量更新
- 加入 OCR（PaddleOCR）与表格结构化解析，覆盖扫描 PDF
- 实现多轮对话记忆与查询改写（HyDE / 多跳检索）
- 增加 Rerank 模型（bge-reranker）二次排序，进一步提升召回质量
- 把评估集扩展到 50+ 题，并接入 CI 做拒答率回归门禁
- ~~提供 Web UI（Streamlit / Gradio）方便非技术用户测试~~ ✅ **已完成：第 7 周接入 Gradio（app.py）**
- Web UI 进阶：多轮对话记忆、切换到 ChatInterface 形态、支持上传自定义文档重建索引

---

## 八、本周复盘

### 踩过的坑

- **模型名写错**：智谱 embedding 初期误用了本地模型名，导致调用失败；正确模型是 `embedding-3`。
- **中英文模型混淆**：`all-MiniLM-L6-v2` 是英文模型，中文负样本相似度全部超阈值，拒答率 0%。换了中文 embedding 才解决——这才是幻觉的真正根因，不是参数问题。
- **依赖缺失**：会话切换导致 Python 环境重置、依赖全丢；重新逐项安装后才恢复。
- **模型下载 502**：HuggingFace 直连失败，改用 `HF_ENDPOINT=https://hf-mirror.com` 镜像成功。
- **同名包导入冲突**：E 盘 `tests/src/` 旧副本干扰导入，用 `pytest.ini` 的 `--import-mode=importlib` 根治，没有删用户手动移动的文件。
- **异常继承踩坑**：自定义 `DocumentError` 继承 `FileNotFoundError`(OSError) 后被 `except OSError` 提前捕获，空文件提示被错改成权限提示；拆分 `path.stat()` 与空文件判断后修复。
- **日志泄露堆栈**：`logging.exception()` 即使在普通模式也会打印 traceback；改为 `logging.debug(..., exc_info=verbose)`。
- **测试入口残留**：`unittest.main()` 未导入且无法收集 pytest 风格用例；统一改为 `pytest.main([__file__])`。
- **评估脚本误标最优**：`--quick` 原来只跑一组基线却标为"最优参数"；改为真正对比基线与定稿参数。

### 学到的点

1. RAG 的核心是**两阶段解耦**：建索引与问答独立，文档更新只需重建索引。
2. 防幻觉是**系统工程**：阈值、Prompt、负样本测试三道防线缺一不可。
3. 参数调优要**用数据说话**：60 组网格扫描 + 综合评分，而不是凭感觉设阈值。
4. Embedding 模型语言必须与语料匹配，这是中文 RAG 最容易忽略的坑。
5. 异常体系要**向后兼容**：多重继承内置异常类型，让旧测试无需重写。
6. 测试要覆盖"怎么被运行"：不仅要 `pytest` 全绿，也要能直接 `python tests/xxx.py` 跑通。

### 下次改进

- 一开始就锁定 embedding 模型语言与后端，避免返工
- 每个模块写完立刻补测试，而不是最后统一补
- 文档与代码同步更新，避免 README 停留在"第 1 天"
- 评估脚本增加断言，防止"最优参数"与 config.py 脱节

---

## 九、开发进度

| 天 | 主题 | 状态 | 关键产出 |
|---|---|---|---|
| 1 | 架构设计 | ✅ 完成 | 目录结构 + 配置骨架 + 模块接口 |
| 2 | 文档预处理 | ✅ 完成 | clean.py / chunk.py + 16 个测试 |
| 3 | 向量存储 | ✅ 完成 | embedder.py / 自研 NumPy 向量库 + 24 个测试 |
| 4 | 检索增强生成 | ✅ 完成 | prompt / generator / retriever / pipeline / CLI |
| 5 | 测试与优化 | ✅ 完成 | evaluation/ + 60 组网格调优 + 幻觉修复 |
| 6 | Bug 与边界 | ✅ 完成 | errors.py + 34 个边界测试，CLI 无裸 traceback |
| 7 | 复盘与 README | ✅ 完成 | 本 README 定稿 + 干净环境自检 + 本周复盘 |

**完成定义核对**：7 天验收全部通过 · `pytest` 115 passed · 评估报告可复现 · 文档外问题明确拒答 · 边界情况不崩溃且提示清晰 · README 覆盖原理与运行方法。
