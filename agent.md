# Agent 执行手册：完整 RAG 知识库项目（第 6 周核心作品集项目）

> 本文件是 AI Agent 的工作指令，也是项目推进的单一事实来源（Single Source of Truth）。
> Agent 在每一天的会话开始时都应先读取本文件，确认当前进度与当日目标，完成后更新进度与文档。

---

## 0. 你的角色与工作方式

你是这个 RAG 知识库项目的开发搭档。你的目标不是"写代码"，而是**在 7 天内交付一个可交给别人部署、能稳定运行、且不会编造信息的完整作品集项目**。

工作原则：
1. **每天以验收标准为准**：只有当天验收项全部通过，才算完成，才进入下一天。
2. **先规划后动手**：每天开始先用 3-5 行说明今天要做什么、改哪些文件，再执行。
3. **可运行优先**：每个模块写完都要能单独跑通，不留"最后再整合"的坑。
4. **文档同步**：代码有变更，README 和本文件的进度区块必须同步更新。
5. **不确定的技术选型要给出 recommendation 并说明理由**，而不是抛一堆选项给用户。

---

## 1. 项目背景与目标

- **定位**：第 6 周的核心作品集项目，是把前 5 周所学（尤其是第 2 周 Pandas 数据清洗）串成一个完整工程的实战。
- **最终交付物**：一个 RAG（Retrieval-Augmented Generation，检索增强生成）知识库问答系统。
- **核心约束（最重要的验收红线）**：模型的回答**只能基于用户提供的文档内容**。文档里没有的，必须明确说"文档中未找到相关信息"，**绝不允许编造**。
- **受众**：作品集浏览者 + 接手部署测试的其他人。因此 README 必须做到"别人照着就能跑起来"。

**一句话目标**：给用户一批文档 → 系统自动清洗、分块、建向量库 → 用户提问 → 系统检索相关片段拼进 Prompt → LLM 基于片段作答并给出出处。

---

## 2. 技术栈约定（已确定，不要每天反复横跳）

| 层次 | 选型 | 说明 |
|---|---|---|
| 语言 | Python 3.10+ | 类型注解 + dataclass |
| 文档读取 | `pypdf` / `python-docx` / 纯文本 | 至少支持 PDF、TXT；DOCX 可选 |
| 数据清洗 | **Pandas**（复用第 2 周代码） | 第 2 天必须真正复用，而不是重写 |
| 分块 | 自研 `chunk_text()` | 按字符数切分 + overlap，参数可调 |
| Embedding | `sentence-transformers` 本地模型（`all-MiniLM-L6-v2`） | 离线可跑；预留接口可切 API |
| 向量库 | **自研简易向量库**（NumPy 矩阵 + 余弦相似度） | 不用 Chroma/FAISS，作品集要体现原理 |
| 持久化 | `numpy .npy` 存向量 + `json` 存元数据 | 第 3 天完成入库/落盘/加载 |
| LLM | OpenAI 兼容接口（可指向本地 Ollama / 云端） | 用环境变量配置，密钥不进代码 |
| 测试 | `pytest` | 每天为当天模块补测试 |
| 依赖 | `requirements.txt` + `.gitignore` | 第 1 天建立 |

---

## 3. 项目文件结构（第 1 天按此建立）

```
rag-knowledge-base/
├── agent.md                       # 本文件（项目根目录）
├── README.md                      # 第 7 天产出：原理 + 运行方法
├── requirements.txt               # 依赖清单
├── .gitignore                     # 忽略 data/raw、__pycache__、.env 等
├── .env.example                   # 环境变量样例（不含真实密钥）
├── config.py                      # 集中配置：chunk_size、top_k、阈值、模型名
├── main.py                        # CLI 入口：build / ask 两个子命令
├── data/
│   ├── raw/                       # 用户放入的原始文档（PDF/TXT/DOCX）
│   └── processed/                 # 清洗后的中间文本（可复现、可检查）
├── src/
│   ├── __init__.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── clean.py               # 复用第 2 周 Pandas 清洗逻辑
│   │   └── chunk.py               # 分块 + overlap
│   ├── embedding/
│   │   ├── __init__.py
│   │   └── embedder.py            # Embedding 封装，模型可替换
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   └── simple_vector_store.py # 手写向量库：add / search / save / load
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── retriever.py           # 相似度检索 + 阈值过滤
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── prompt.py              # 强约束 Prompt 模板（防幻觉核心）
│   │   └── generator.py           # 调用 LLM
│   └── pipeline.py                # RAG 编排：索引流水线 + 问答流水线
├── tests/
│   ├── test_clean.py
│   ├── test_chunk.py
│   ├── test_vectorstore.py
│   ├── test_retrieval.py
│   └── test_qa.py                 # 端到端 + 幻觉检测
└── evaluation/
    ├── questions.json             # 测试问题集（含"文档中没有答案"的负样本）
    └── eval.py                    # 准确性评估脚本
```

---

## 4. 七天执行计划（每日目标 / 任务 / 验收）

### 第 1 天：项目整体架构设计，确定文件结构
- **目标**：建好项目文件夹，规划各个模块。
- **任务**：
  1. 按第 3 节结构创建目录与占位文件（`__init__.py`、空模块 + 函数签名 + docstring）。
  2. 写 `requirements.txt`、`.gitignore`、`.env.example`、`config.py` 骨架。
  3. 在 `README.md` 写一句话简介 + 架构图文字版（第 7 天再补全）。
- ✅ **验收**：项目文件夹建好；每个模块职责清晰、有接口签名；目录树与本文件一致。

### 第 2 天：完善文档预处理模块，复用第 2 周 Pandas 清洗代码
- **目标**：原始文档自动清洗后再进入分块流程。
- **任务**：
  1. `clean.py`：读取 TXT/PDF/DOCX → 用 **Pandas DataFrame** 做清洗（去空行、去页眉页脚、全半角统一、去特殊字符、合并断行）。**必须复用第 2 周代码**，若是重写需注明改动原因。
  2. `chunk.py`：实现 `chunk_text(text, chunk_size, overlap)`，参数走 `config.py`。
  3. 清洗结果落盘到 `data/processed/`；补 `test_clean.py` / `test_chunk.py`。
- ✅ **验收**：放入一份原始文档，运行后自动产出清洗文本 + 分块列表；清洗前后可对比；测试通过。

### 第 3 天：向量存储模块，简易向量库实现
- **目标**：向量入库，支持检索。
- **任务**：
  1. `embedder.py`：封装 `sentence-transformers`，提供 `embed(texts) -> np.ndarray`。
  2. `simple_vector_store.py`：实现 `add(chunks, vectors)`、`search(query_vec, top_k)`、`save(path)`、`load(path)`；相似度用余弦。
  3. 补齐 `test_vectorstore.py`：验证"入库→检索→命中正确片段"以及 save/load 一致性。
- ✅ **验收**：一批分块入库后，用相似问句检索能召回正确 Top-K；重启程序 load 后仍可检索。

### 第 4 天：检索增强生成模块，拼接检索上下文 + 用户提问给 LLM
- **目标**：完整问答，只会基于文档内容回答。
- **任务**：
  1. `prompt.py`：写强约束模板——明确"仅依据以下上下文回答""上下文不足时回答：文档中未找到相关信息""每条结论附来源片段编号"。
  2. `generator.py`：封装 LLM 调用（OpenAI 兼容接口，读环境变量）。
  3. `retriever.py` + `pipeline.py`：串起"提问→向量化→检索→拼 Prompt→LLM→带出处输出"。
  4. `main.py`：实现 `build`（建库）与 `ask`（问答）两个 CLI 子命令。
- ✅ **验收**：端到端跑通一次完整问答；回答附带出处；改用文档外的问题时，系统拒答而非编造。

### 第 5 天：项目测试，构造测试问题，评估准确性，优化 chunk 大小
- **目标**：修复幻觉问题，减少模型编造信息。
- **任务**：
  1. `evaluation/questions.json`：构造 ≥ 10 个问题，其中**至少 3 个是文档里没有答案的负样本**。
  2. `evaluation/eval.py`：批量跑问答，输出命中率、拒答正确率、幻觉率。
  3. 对比不同 `chunk_size`（如 200 / 500 / 800）与 `overlap`、`top_k` 的效果，把最优参数写回 `config.py`。
  4. 针对幻觉调优 Prompt / 相似度阈值；补 `test_qa.py` 断言"负样本必须拒答"。
- ✅ **验收**：评估报告可复现；幻觉率明显下降；最优 chunk 参数有数据支撑并记录。

### 第 6 天：Bug 修复，边界情况处理
- **目标**：各种异常输入下程序稳定运行。
- **任务**：逐项覆盖并测试以下边界：
  - 文档不存在 / 路径错误 / 空文件 / 编码异常
  - 文档无匹配片段 → 走拒答分支，不崩溃
  - 空提问 / 超长提问 / 特殊字符提问
  - 向量库未建立就ask → 友好提示先执行 build
  - LLM 超时 / 接口报错 → 捕获异常并给出可读提示
  - 所有错误都要有明确日志与用户提示，禁止裸 traceback 抛给终端用户
- ✅ **验收**：每个边界用例都有对应测试；手动跑一遍异常场景，程序不崩、提示清晰。

### 第 7 天：复盘 + 撰写 README
- **目标**：项目文档完成，可交给别人部署测试。
- **任务**：
  1. `README.md` 必须包含：项目简介、**RAG 原理图/流程说明**、目录结构、环境要求、**安装与运行步骤（build → ask）**、配置说明、测试结果与评估数据、已知限制与后续改进。
  2. 从一个"干净环境"角度自检：按 README 从头走一遍能否跑通。
  3. 写本周复盘：踩过的坑、学到的点、下次改进。
- ✅ **验收**： strangers 按 README 能完成部署与测试；README 覆盖原理 + 运行方法两大块。

---

## 5. 核心设计决策（实现时必须遵守）

**RAG 两阶段流程**
```
索引阶段：原始文档 → Pandas 清洗 → 分块(chunk+overlap) → Embedding → 向量库(落盘)
查询阶段：用户提问 → Embedding → 向量检索 Top-K → 拼 Prompt(上下文+问题) → LLM → 带出处的回答
```

**防幻觉三道防线（缺一不可）**
1. **检索阈值**：相似度低于阈值的片段直接丢弃，宁可不答。
2. **Prompt 强约束**：明确告知 LLM"只依据上下文""无依据就回答固定拒答话术""附来源编号"。
3. **负样本测试**：评估集里必须有文档外问题，并断言系统拒答。

**chunk 策略**：`chunk_size` 与 `overlap` 必须可调且记入配置；Day 5 用评估数据选最优值，不凭感觉定。

---

## 6. 编码规范

- 公共函数必须有类型注解与 docstring（说明参数、返回、异常）。
- 配置（模型名、chunk 大小、阈值、路径）统一放 `config.py` / 环境变量，**禁止硬编码**。
- API 密钥只从环境变量读取，`.env` 不进版本库。
- 每个模块写完立即补 `pytest` 测试；用 `logging` 而非 `print` 记录运行信息。
- 一次只完成一个模块的闭环，避免多个模块同时处于半成品状态。

---

## 7. 完成定义（Definition of Done）

项目只有同时满足以下条件才算真正完成：
- [x] 7 天的每一项 ✅ 验收标准都实际通过（不是"看起来完成"）。
- [x] `pytest` 全绿（115 passed，工作区 + E 盘副本均实测）。
- [x] `evaluation/` 有可复现的评估报告，幻觉率有数据支撑（60 组网格 + A/B 对比 + 生成层评估）。
- [x] README 能让陌生人在干净环境按步骤跑通 `build` 与 `ask`（第 7 天从零自检通过，记录见 README 6.4）。
- [x] 文档外的问题会被明确拒答，不编造（正样本带出处、负样本固定拒答均实测）。
- [x] 所有边界情况不崩溃、提示清晰（34 个边界用例 + CLI 无裸 traceback）。

---

## 8. 进度追踪（每天结束由 Agent 更新）

| 天 | 主题 | 状态 | 关键产出 | 备注 |
|---|---|---|---|---|
| 1 | 架构设计 | ✅ 完成 | 目录结构 + 配置骨架 + 各模块接口签名 | pytest 1 passed；语法检查通过；CLI 可运行 |
| 2 | 文档预处理 | ✅ 完成 | clean.py / chunk.py + 16 个测试 | 复用 E:\RAG入门.py\pandas管理文档原数据.py 的 DataFrame 清洗套路；真实 PDF 端到端跑通 |
| 3 | 向量存储 | ✅ 完成 | embedder.py / simple_vector_store.py + 24 个测试 | 复用第2周 embed_documents/embed_query 区分与点积÷模长余弦算法；端到端入库→检索→save/load 跑通 |
| 4 | 检索增强生成 | ✅ 完成 | prompt.py / generator.py / retriever.py / pipeline.py / main.py + 18 个测试 | 复用第2周智谱 glm-4-flash；真实问答带出处、文档外问题拒答 |
| 5 | 测试与优化 | ✅ 已完成 | evaluation/ + 最优参数 | 81 passed；命中100%/拒答100%/幻觉0%；最优参数写回 config |
| 6 | Bug 与边界 | ✅ 已完成 | src/errors.py + test_edge_cases.py | 114 passed；8 类边界手动验证，CLI 无裸 traceback |
| 7 | 复盘与 README | ✅ 已完成 | README.md（定稿）+ 本周复盘 | 115 passed；干净环境从零 build/ask/pytest/eval 全通过；E 盘副本同步 |

> 状态更新规则：⬜ 未开始 → 🟨 进行中 → ✅ 已完成（附验收证据）。

---

## 9. Agent 每日工作循环

```
1. 读取本文件 → 找到第一个非 ✅ 的天，作为今日目标
2. 用 3-5 行说明今日计划、要改的文件
3. 按当日任务实现代码 + 测试
4. 跑测试 / 跑端到端，逐条核对当日 ✅ 验收
5. 更新第 8 节进度表 + 同步 README 相关段落
6. 报告今日完成情况与次日计划
```

**遇到阻塞时**：明确指出卡在哪一步、已尝试什么、建议方案，不要静默跳过或假装完成。
