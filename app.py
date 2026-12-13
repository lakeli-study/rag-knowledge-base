# -*- coding: utf-8 -*-
"""
第7周第3天（作品集冲刺增强版）：RAG 网页知识库问答。

在第3天基础上做三项体验增强：
1. 加载提示可见：提交后按钮变「⏳ 思考中…」并禁用，配合状态文案 + 进度条，
   截图/肉眼都能看出"正在工作"，不会再以为卡住。
2. 出处可展开：每个召回片段用 HTML <details> 折叠面板展示来源文件、块号、
   相似度与原文，点击即可展开查看，作品集说服力更强。
3. 流式打字机：直接调用智谱 SDK 的 stream=True，逐 token 输出到答案框，
   生成过程可见、体验流畅。

运行方式（从项目根目录 E:/rag-knowledge-base 执行）：
    "E:/gradio-venv/Scripts/python.exe" app.py
浏览器打开 http://127.0.0.1:7860
"""
from __future__ import annotations

import sys
import html
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import gradio as gr

import config
from src.errors import RAGError
from src.generation.prompt import build_messages
from src.pipeline import RAGPipeline

# 全局只初始化一次：向量库只加载一次，避免每次提问重复读盘/重建
print("⏳ 正在加载 RAG 知识库...")
pipeline = RAGPipeline()
print("✅ 知识库加载完成！")

MAX_TOP_K = 9  # 当前向量库共 9 个片段


def build_sources_html(results) -> str:
    """把检索结果渲染成可展开的 <details> 折叠面板列表。"""
    if not results:
        return ""
    parts = [
        "<details style='margin:6px 0;border:1px solid #e2e8f0;border-radius:8px;padding:8px 12px;'>"
        "<summary style='cursor:pointer;font-weight:600;'>"
        f"📎 片段{idx} · 来源：{html.escape(str(doc.get('source', '未知文档')))}"
        f" · 块{html.escape(str(doc.get('chunk_id', '?')))} · 相似度 {score:.3f}"
        "（点击展开原文）"
        "</summary>"
        "<div style='margin-top:8px;line-height:1.7;color:#334155;white-space:pre-wrap;'>"
        f"{html.escape(str(doc.get('text', '')))}"
        "</div></details>"
        for idx, (doc, score) in enumerate(results, start=1)
    ]
    return "\n".join(parts)


def ask(question: str, top_k: int, progress: gr.Progress = gr.Progress()):
    """
    处理函数：问题 + 检索条数 -> 流式答案 + 可展开出处。
    用 yield 逐步输出：检索中 -> 边生成边输出 -> 末尾附出处面板。
    """
    if not question or not question.strip():
        yield "请输入具体问题后再提问。", ""
        return

    pipeline.retriever.top_k = int(top_k)

    try:
        # 确保索引已加载（pipeline.ask 内部也有此逻辑，这里手动编排需要自己做）
        if len(pipeline.store) == 0:
            pipeline.store.load(config.VECTOR_STORE_DIR)

        progress(0.15, desc="正在向量化问题并检索知识库…")
        yield "⏳ 正在从知识库检索最相关的片段…", ""

        results = pipeline.retriever.retrieve(question)
        sources_html = build_sources_html(results)

        if not results:
            # 阈值过滤后无匹配片段：防幻觉，直接拒答（不调用 LLM）
            progress(1.0, desc="完成")
            yield config.REFUSAL_ANSWER, sources_html
            return

        context = pipeline.retriever.build_context(results)
        messages = build_messages(question, context)

        progress(0.4, desc="检索完成，正在流式生成答案…")
        answer_buf = ""
        yield "⏳ 已检索到相关片段，正在生成答案…", sources_html

        # 流式调用：逐 chunk yield，形成打字机效果
        resp = pipeline.generator._client.chat.completions.create(
            model=pipeline.generator.model,
            messages=messages,
            temperature=pipeline.generator.temperature,
            stream=True,
        )
        for chunk in resp:
            delta = chunk.choices[0].delta
            token = getattr(delta, "content", None) if delta else None
            if token:
                answer_buf += token
                yield answer_buf, sources_html

        progress(1.0, desc="回答生成完成")
        yield answer_buf, sources_html

    except RAGError as exc:
        yield f"❌ {exc.user_message}", ""
    except Exception as exc:
        yield f"❌ 出错了：{exc}", ""


with gr.Blocks(title="RAG 网页知识库问答", analytics_enabled=False) as demo:
    gr.Markdown(
        """
        # 📚 RAG 网页知识库问答
        基于 **本地知识库检索 + 大模型生成**，输入问题即可获得带出处的回答。
        可调节「检索条数」观察召回片段数量对答案的影响；答案下方的出处可点击展开查看原文。
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            question = gr.Textbox(
                lines=5, label="你的问题",
                placeholder="例如：RAG 的全称和核心思想是什么？",
            )
            top_k = gr.Slider(
                minimum=1, maximum=MAX_TOP_K, value=3, step=1,
                label="检索条数（Top-K）",
                info="召回的相似片段数量：越大上下文越丰富，但也可能引入噪声。默认 3。",
            )
            submit_btn = gr.Button("提交问题", variant="primary")
            status = gr.Markdown("*状态：就绪，请输入问题。*")
        with gr.Column(scale=1):
            answer = gr.Textbox(lines=10, label="回答（含出处编号）", buttons=["copy"])
            sources = gr.Markdown(label="检索到的原文片段", sanitize_html=False)

    gr.Examples(
        examples=[
            ["RAG 的全称和核心思想是什么？", 3],
            ["文本切分时的 chunk_size 和 chunk_overlap 有什么作用？", 3],
            ["向量检索是怎么做的？", 5],
        ],
        inputs=[question, top_k],
        label="试试这些示例问题",
    )

    def set_loading():
        """提交瞬间：按钮变''思考中''并禁用，状态文案提示——加载态肉眼/截图都可见。"""
        return (
            gr.update(value="⏳ 思考中…", interactive=False),
            gr.update(value="**状态：🔄 正在检索知识库并生成答案，请稍候…**"),
        )

    def ask_with_status(q, k, progress=gr.Progress()):
        """包装 ask：先更新状态文案，再流式输出答案。"""
        yield from ask(q, k, progress)

    def reset_button():
        return gr.update(value="提交问题", interactive=True)

    def finish_status():
        return gr.update(value="*状态：✅ 回答完成，可继续提问。*")

    # 事件链：提交 -> 置加载态 -> 流式问答 -> 恢复按钮 + 完成状态
    submit_btn.click(fn=set_loading, outputs=[submit_btn, status]).then(
        fn=ask_with_status,
        inputs=[question, top_k],
        outputs=[answer, sources],
    ).then(fn=reset_button, outputs=[submit_btn]).then(
        fn=finish_status, outputs=[status]
    )

    question.submit(fn=set_loading, outputs=[submit_btn, status]).then(
        fn=ask_with_status,
        inputs=[question, top_k],
        outputs=[answer, sources],
    ).then(fn=reset_button, outputs=[submit_btn]).then(
        fn=finish_status, outputs=[status]
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)
