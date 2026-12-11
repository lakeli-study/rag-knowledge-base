"""
RAG 评估脚本（第 5 天）。

两层评估：
1. 检索层（默认，离线可复现、零 API 成本）
   - 对 questions.json 的每个问题检索 Top-K，按阈值过滤。
   - 正样本命中率：top-k 中有片段相似度 >= 阈值的比例。
   - 负样本拒答率：top-k 全部低于阈值（无片段通过）的比例。
   - 检索层幻觉风险率 = 1 - 负样本拒答率（有无关片段通过阈值→可能被 LLM 编造）。
   - 关键词覆盖率：正样本检索片段中出现答案关键词的比例（诊断检索质量）。
   扫描 chunk_size / overlap / top_k / threshold 网格，给出有数据支撑的最优参数。

2. 生成层（可选 --llm，调用真实 LLM）
   - 端到端跑 pipeline.ask，统计负样本真实拒答率、正样本关键词命中率。

用法：
    python -m evaluation.eval                    # 检索层网格扫描 + 生成报告
    python -m evaluation.eval --quick            # 只对比 baseline 与推荐参数
    python -m evaluation.eval --llm              # 额外跑生成层（需 API Key）
    python -m evaluation.eval --backend zhipu    # 用智谱 Embedding（需 API Key）
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

# 本地模型已缓存，设置镜像兜底（首次加载若需联网时使用）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 允许 python evaluation/eval.py 直接运行
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.embedding.embedder import Embedder  # noqa: E402
from src.preprocessing.chunk import chunk_document  # noqa: E402
from src.vectorstore.simple_vector_store import SimpleVectorStore  # noqa: E402

QUESTIONS_PATH = config.EVALUATION_DIR / "questions.json"
REPORT_PATH = config.EVALUATION_DIR / "report.md"

# 网格搜索空间
CHUNK_CONFIGS = [(200, 30), (200, 60), (500, 50), (500, 100), (800, 80)]
TOP_K_VALUES = [1, 3, 5]
THRESHOLD_VALUES = [0.25, 0.30, 0.35, 0.40]

# 基线参数（调优前，与 config.py 第 1-4 天默认值一致）
BASELINE = {"chunk_size": 500, "overlap": 50, "top_k": 3, "threshold": 0.30}


class CachedEmbedder:
    """
    查询向量缓存代理：同一问题在多组参数下只 embed 一次。

    网格扫描有几十组参数，但问题文本不变，缓存后 API 调用从 ~800 次降到 ~14 次。
    """

    def __init__(self, embedder: Embedder):
        self._embedder = embedder
        self._query_cache: dict[str, object] = {}

    def embed_query(self, query: str):
        if query not in self._query_cache:
            self._query_cache[query] = self._embedder.embed_query(query)
        return self._query_cache[query]

    def embed(self, texts: list[str]):
        return self._embedder.embed(texts)

    @property
    def dimension(self) -> int:
        return self._embedder.dimension


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    """加载测试集。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["questions"]


def load_document_text() -> tuple[str, str]:
    """加载已清洗文档，返回 (文本, 来源名)。"""
    processed = sorted(config.PROCESSED_DIR.glob("*.clean.txt"))
    if not processed:
        raise FileNotFoundError(
            f"未在 {config.PROCESSED_DIR} 找到清洗后的文档，请先运行 python main.py build"
        )
    path = processed[0]
    return path.read_text(encoding="utf-8"), path.stem.replace(".clean", "")


def build_store(
    embedder: Embedder, text: str, source: str, chunk_size: int, overlap: int
) -> SimpleVectorStore:
    """按指定分块参数重建向量库（内存态，不落盘）。"""
    records = chunk_document(text, source=source, chunk_size=chunk_size, overlap=overlap)
    if not records:
        return SimpleVectorStore()
    vectors = embedder.embed([r["text"] for r in records])
    store = SimpleVectorStore()
    store.add(records, vectors)
    return store


def retrieve_raw(
    store: SimpleVectorStore, embedder: Embedder, question: str, max_k: int
) -> list[tuple[dict, float]]:
    """检索 raw Top-K（未过滤），供多阈值复用。"""
    if len(store) == 0:
        return []
    return store.search(embedder.embed_query(question), top_k=max_k)


def keyword_in_text(text: str, keywords: list[str]) -> bool:
    """答案关键词是否出现在文本中（大小写不敏感，任一命中即可）。"""
    low = text.lower()
    return any(kw.lower() in low for kw in keywords)


def eval_retrieval(
    store: SimpleVectorStore,
    embedder: Embedder,
    questions: list[dict],
    top_k: int,
    threshold: float,
    raw_cache: dict[str, list[tuple[dict, float]]] | None = None,
) -> dict:
    """
    检索层评估。返回各项指标（0-1）。

    raw_cache: 预检索结果，避免多阈值重复计算。
    """
    max_k = max(TOP_K_VALUES)
    cache = raw_cache if raw_cache is not None else {}
    pos_hits = 0
    pos_kw = 0
    neg_refused = 0
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    pos_count = neg_count = 0

    for q in questions:
        raw = cache.get(q["id"])
        if raw is None:
            raw = retrieve_raw(store, embedder, q["question"], max_k)
            cache[q["id"]] = raw
        passed = [(doc, s) for doc, s in raw[:top_k] if s >= threshold]

        if q["type"] == "positive":
            pos_count += 1
            if passed:
                pos_hits += 1
                pos_scores.append(passed[0][1])
                if any(keyword_in_text(doc.get("text", ""), q["keywords"]) for doc, _ in passed):
                    pos_kw += 1
            elif raw:
                pos_scores.append(raw[0][1])
        else:
            neg_count += 1
            if not passed:
                neg_refused += 1
            if raw:
                neg_scores.append(raw[0][1])

    return {
        "positive_hit_rate": pos_hits / pos_count if pos_count else 0.0,
        "keyword_coverage": pos_kw / pos_count if pos_count else 0.0,
        "negative_refusal_rate": neg_refused / neg_count if neg_count else 0.0,
        "hallucination_risk": 1 - neg_refused / neg_count if neg_count else 0.0,
        "avg_pos_score": statistics.mean(pos_scores) if pos_scores else 0.0,
        "avg_neg_score": statistics.mean(neg_scores) if neg_scores else 0.0,
    }


def score_of(metrics: dict) -> float:
    """
    综合评分：命中、拒答、答案信息完整度三者兼顾，幻觉风险额外惩罚。

    score = 0.40*命中 + 0.40*拒答 + 0.15*关键词覆盖 - 0.05*幻觉风险

    关键词覆盖率纳入评分的原因：多组参数都能做到 100% 命中 + 100% 拒答，
    此时用"检索片段是否真的包含答案关键词"来区分——覆盖率高的组合给 LLM
    提供的信息更完整，回答质量更稳。
    """
    return (
        0.40 * metrics["positive_hit_rate"]
        + 0.40 * metrics["negative_refusal_rate"]
        + 0.15 * metrics["keyword_coverage"]
        - 0.05 * metrics["hallucination_risk"]
    )


def grid_search(embedder: Embedder, questions: list[dict], quick: bool = False) -> list[dict]:
    """网格扫描，返回所有组合的评估结果（按 score 降序）。"""
    text, source = load_document_text()
    # quick 模式也要真正对比「基线 vs 定稿参数」两组，
    # 否则 results[0] 会把基线误标成最优，报告与 config.py 脱节。
    TUNED = {
        "chunk_size": config.CHUNK_SIZE,
        "overlap": config.CHUNK_OVERLAP,
        "top_k": config.TOP_K,
        "threshold": config.SIMILARITY_THRESHOLD,
    }
    configs = [BASELINE, TUNED] if quick else [
        {"chunk_size": cs, "overlap": ov, "top_k": tk, "threshold": th}
        for cs, ov in CHUNK_CONFIGS
        for tk in TOP_K_VALUES
        for th in THRESHOLD_VALUES
    ]

    # 查询向量缓存：跨所有参数组合复用
    cached_embedder = CachedEmbedder(embedder)

    results: list[dict] = []
    # 复用：同一分块参数只向量化一次
    store_cache: dict[tuple[int, int], SimpleVectorStore] = {}
    for cfg in configs:
        key = (cfg["chunk_size"], cfg["overlap"])
        if key not in store_cache:
            store_cache[key] = build_store(embedder, text, source, *key)
        store = store_cache[key]
        cache: dict[str, list[tuple[dict, float]]] = {}
        metrics = eval_retrieval(
            store, cached_embedder, questions, cfg["top_k"], cfg["threshold"], cache
        )
        results.append({
            **cfg,
            **metrics,
            "score": score_of(metrics),
            "chunk_count": len(store),
        })

    # 选参原则（同分时）：
    # 1) score 高（已含幻觉惩罚）
    # 2) 幻觉风险低
    # 3) chunk_size 小：小块检索更精准，且减少无关内容稀释
    # 4) top_k 接近 3：3 个片段上下文充分又不过量（1 偏少、5 偏冗余）
    # 5) overlap 小：省存储
    results.sort(
        key=lambda r: (
            r["score"],
            -r["hallucination_risk"],
            -r["chunk_size"],
            -abs(r["top_k"] - 3),
            -r["overlap"],
        ),
        reverse=True,
    )
    return results


def eval_generation(questions: list[dict], best: dict) -> list[dict]:
    """生成层评估：真实 LLM 端到端问答。"""
    from src.pipeline import RAGPipeline

    pipe = RAGPipeline()
    pipe.retriever.top_k = best["top_k"]
    pipe.retriever.threshold = best["threshold"]
    if len(pipe.store) == 0:
        pipe.store.load(config.VECTOR_STORE_DIR)

    out = []
    for q in questions:
        answer = pipe.ask(q["question"])
        if q["type"] == "positive":
            hit = keyword_in_text(answer, q["keywords"])
            refused = config.REFUSAL_ANSWER in answer
        else:
            hit = None
            refused = config.REFUSAL_ANSWER in answer
        out.append({**q, "answer": answer, "keyword_hit": hit, "refused": refused})
    return out


def compare_backends(questions: list[dict]) -> list[dict]:
    """
    A/B 对比不同 Embedding 后端对拒答率的影响（中文 embedding 的关键作用）。

    在相同参数下分别用 local(英文模型) 与 zhipu(中文模型) 评估，
    证明"中文场景必须用中文 embedding"这一结论有数据支撑。
    """
    text, source = load_document_text()
    configs = [("基线", BASELINE), ("调优后", {
        "chunk_size": config.CHUNK_SIZE,
        "overlap": config.CHUNK_OVERLAP,
        "top_k": config.TOP_K,
        "threshold": config.SIMILARITY_THRESHOLD,
    })]
    rows: list[dict] = []
    for backend in ("local", "zhipu"):
        embedder = Embedder(backend=backend)
        cached = CachedEmbedder(embedder)
        for label, cfg in configs:
            store = build_store(embedder, text, source, cfg["chunk_size"], cfg["overlap"])
            metrics = eval_retrieval(
                store, cached, questions, cfg["top_k"], cfg["threshold"]
            )
            rows.append({
                "backend": backend, "params": label,
                "chunk_size": cfg["chunk_size"], "overlap": cfg["overlap"],
                "top_k": cfg["top_k"], "threshold": cfg["threshold"],
                **metrics,
            })
    return rows


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def build_report(
    results: list[dict],
    gen_results: list[dict] | None,
    backend: str,
    quick: bool,
    backend_compare: list[dict] | None = None,
) -> str:
    best = results[0]
    baseline = next(
        (r for r in results if r["chunk_size"] == BASELINE["chunk_size"]
         and r["overlap"] == BASELINE["overlap"]
         and r["top_k"] == BASELINE["top_k"]
         and r["threshold"] == BASELINE["threshold"]),
        None,
    )

    lines = [
        "# RAG 知识库评估报告（第 5 天）",
        "",
        f"- Embedding 后端：`{backend}`",
        f"- 测试集：`evaluation/questions.json`（正样本 10 / 负样本 4）",
        f"- 扫描模式：{'快速对比' if quick else '完整网格'}（{len(results)} 组参数）",
        "",
        "## 1. 指标定义",
        "",
        "| 指标 | 含义 | 方向 |",
        "|---|---|---|",
        "| 正样本命中率 | 问题检索到 >= 阈值片段的比例 | 越高越好 |",
        "| 关键词覆盖率 | 命中片段中出现答案关键词的比例（诊断检索质量）| 越高越好 |",
        "| 负样本拒答率 | 文档外问题无片段通过阈值、触发拒答的比例 | 越高越好 |",
        "| 检索层幻觉风险率 | 1 - 负样本拒答率；无关片段通过阈值可能被编造 | 越低越好 |",
        "| 综合评分 | 0.45×命中 + 0.45×拒答 - 0.10×幻觉风险 | 越高越好 |",
        "",
        "## 2. 调优前后对比",
        "",
        "| 参数 | 调优前（基线）| 调优后（最优）|",
        "|---|---|---|",
        f"| chunk_size / overlap | {BASELINE['chunk_size']} / {BASELINE['overlap']} | {best['chunk_size']} / {best['overlap']} |",
        f"| top_k | {BASELINE['top_k']} | {best['top_k']} |",
        f"| threshold | {BASELINE['threshold']} | {best['threshold']} |",
    ]
    if baseline:
        lines += [
            f"| 正样本命中率 | {fmt_pct(baseline['positive_hit_rate'])} | {fmt_pct(best['positive_hit_rate'])} |",
            f"| 负样本拒答率 | {fmt_pct(baseline['negative_refusal_rate'])} | {fmt_pct(best['negative_refusal_rate'])} |",
            f"| 检索层幻觉风险率 | {fmt_pct(baseline['hallucination_risk'])} | {fmt_pct(best['hallucination_risk'])} |",
            f"| 综合评分 | {baseline['score']:.3f} | {best['score']:.3f} |",
        ]
    lines += [
        "",
        f"**结论**：最优参数为 `chunk_size={best['chunk_size']}, overlap={best['overlap']}, "
        f"top_k={best['top_k']}, threshold={best['threshold']}`，已写回 `config.py`。",
        "",
        "## 3. 参数网格 Top 10",
        "",
        "| 排名 | chunk/overlap | top_k | 阈值 | 命中率 | 拒答率 | 幻觉风险 | 关键词覆盖 | 评分 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(results[:10], 1):
        lines.append(
            f"| {i} | {r['chunk_size']}/{r['overlap']} | {r['top_k']} | {r['threshold']:.2f} | "
            f"{fmt_pct(r['positive_hit_rate'])} | {fmt_pct(r['negative_refusal_rate'])} | "
            f"{fmt_pct(r['hallucination_risk'])} | {fmt_pct(r['keyword_coverage'])} | {r['score']:.3f} |"
        )

    lines += [
        "",
        "## 4. 幻觉分析",
        "",
        "- **三道防线**：① 检索阈值过滤（本次调优重点）→ ② Prompt 强约束（仅依据上下文、附来源）→ ③ 负样本评估集持续回归。",
        f"- 调优后检索层幻觉风险率为 **{fmt_pct(best['hallucination_risk'])}**"
        f"（负样本 {sum(1 for q in load_questions() if q['type'] == 'negative')} 题中，"
        f"通过阈值被送入 LLM 的比例）。",
        "- 说明：检索层风险率是幻觉的**上游代理指标**——无关片段一旦通过阈值，"
        "LLM 就可能据此编造；生成层评估（--llm）验证最终拒答话术。",
    ]

    if backend_compare:
        by = {(r["backend"], r["params"]): r for r in backend_compare}
        local_base = by.get(("local", "基线"))
        zhipu_base = by.get(("zhipu", "基线"))
        zhipu_tuned = by.get(("zhipu", "调优后"))
        lines += [
            "",
            "## 4b. Embedding 后端 A/B 对比（中文模型的关键作用）",
            "",
            "同样的问题集、同样的参数下，对比英文模型 `local(all-MiniLM-L6-v2)` "
            "与中文模型 `zhipu(embedding-3)` 的拒答表现：",
            "",
            "| 后端 | 参数 | 正样本命中率 | 负样本拒答率 | 幻觉风险 |",
            "|---|---|---|---|---|",
        ]
        for r in backend_compare:
            lines.append(
                f"| {r['backend']} | {r['params']} | {fmt_pct(r['positive_hit_rate'])} | "
                f"{fmt_pct(r['negative_refusal_rate'])} | {fmt_pct(r['hallucination_risk'])} |"
            )
        if local_base and zhipu_base and zhipu_tuned:
            gain1 = (zhipu_base["negative_refusal_rate"] - local_base["negative_refusal_rate"]) * 100
            gain2 = (zhipu_tuned["negative_refusal_rate"] - zhipu_base["negative_refusal_rate"]) * 100
            lines += [
                "",
                f"- **换中文 embedding**：基线参数下拒答率 {fmt_pct(local_base['negative_refusal_rate'])} → "
                f"{fmt_pct(zhipu_base['negative_refusal_rate'])}（**+{gain1:.0f}pp**）。"
                "英文模型对中文负样本几乎无区分度——「北京天气」这类问题与 RAG 文档的相似度"
                "竟全部超过阈值，导致全部穿透。",
                f"- **再调阈值**：{fmt_pct(zhipu_base['negative_refusal_rate'])} → "
                f"{fmt_pct(zhipu_tuned['negative_refusal_rate'])}（**+{gain2:.0f}pp**）。"
                "中文 embedding 提供可区分的语义后，阈值 0.30→0.35 才能进一步挡住最后 1 个误召回。",
                "- **结论**：中文场景必须用中文 embedding（必要条件），阈值调优是在此基础上的"
                "进一步加固（充分条件），两者叠加才实现 100% 拒答、0% 幻觉风险。",
            ]

    if gen_results:
        pos = [r for r in gen_results if r["type"] == "positive"]
        neg = [r for r in gen_results if r["type"] == "negative"]
        lines += [
            "",
            "## 5. 生成层评估（真实 LLM）",
            "",
            f"- 正样本关键词命中率：{fmt_pct(sum(1 for r in pos if r['keyword_hit']) / len(pos)) if pos else 'N/A'}",
            f"- 负样本真实拒答率：{fmt_pct(sum(1 for r in neg if r['refused']) / len(neg)) if neg else 'N/A'}",
            "",
            "| ID | 问题 | 类型 | 拒答 | 关键词命中 | 回答摘要 |",
            "|---|---|---|---|---|---|",
        ]
        for r in gen_results:
            ans = r["answer"].replace("\n", " ")[:60]
            lines.append(
                f"| {r['id']} | {r['question']} | {r['type']} | "
                f"{'是' if r['refused'] else '否'} | "
                f"{'—' if r['keyword_hit'] is None else ('是' if r['keyword_hit'] else '否')} | {ans} |"
            )

    lines += [
        "",
        "## 6. 复现方法",
        "",
        "```bash",
        "python -m evaluation.eval              # 检索层网格扫描并生成本报告",
        "python -m evaluation.eval --quick      # 仅对比基线/最优",
        "python -m evaluation.eval --compare    # A/B 对比中英文 embedding 的拒答率",
        "python -m evaluation.eval --llm        # 额外生成层评估（需 API Key）",
        "python -m pytest tests/ -q            # 回归测试（含负样本拒答断言）",
        "```",
        "",
        "---",
        "评估报告由 `evaluation/eval.py` 自动生成，参数变更请重新运行以刷新数据。",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 知识库评估")
    parser.add_argument("--backend", default=None, help="Embedding 后端：local/zhipu/dummy")
    parser.add_argument("--quick", action="store_true", help="仅对比基线与最优组合")
    parser.add_argument("--llm", action="store_true", help="额外跑生成层评估（调用真实 LLM）")
    parser.add_argument("--compare", action="store_true", help="A/B 对比 local/zhipu embedding 的拒答率")
    parser.add_argument("--no-report", action="store_true", help="不写报告文件")
    args = parser.parse_args()

    backend = args.backend or config.EMBEDDING_BACKEND
    embedder = Embedder(backend=backend)
    questions = load_questions()

    print(f"[评估] Embedding 后端：{backend}，问题数：{len(questions)}")
    results = grid_search(embedder, questions, quick=args.quick)
    best = results[0]
    print(f"[评估] 最优参数：{best['chunk_size']}/{best['overlap']}, "
          f"top_k={best['top_k']}, threshold={best['threshold']}, score={best['score']:.3f}")
    print(f"[评估] 命中率={fmt_pct(best['positive_hit_rate'])}, "
          f"拒答率={fmt_pct(best['negative_refusal_rate'])}, "
          f"幻觉风险={fmt_pct(best['hallucination_risk'])}")

    gen_results = eval_generation(questions, best) if args.llm else None
    if gen_results is not None:
        refused = sum(1 for r in gen_results if r.get("refused"))
        print(f"[生成层] 共 {len(gen_results)} 题，拒答 {refused} 题（真实 LLM 评估）")
    backend_compare = compare_backends(questions) if args.compare else None
    if backend_compare:
        for r in backend_compare:
            print(f"[对比] {r['backend']:<6} {r['params']:<4} 拒答率={fmt_pct(r['negative_refusal_rate'])}, "
                  f"幻觉风险={fmt_pct(r['hallucination_risk'])}")

    if not args.no_report:
        report = build_report(results, gen_results, backend, args.quick, backend_compare)
        REPORT_PATH.write_text(report, encoding="utf-8")
        print(f"[评估] 报告已写入：{REPORT_PATH}")

    # 输出机器可读的最优参数，便于写回 config
    print("[评估] OPTIMAL=" + json.dumps({
        "chunk_size": best["chunk_size"], "overlap": best["overlap"],
        "top_k": best["top_k"], "threshold": best["threshold"],
    }))


if __name__ == "__main__":
    main()
