# -*- coding: utf-8 -*-
"""双击即可使用的知识库问答入口"""
import sys
import io

# 强制 UTF-8 输出，防止中文乱码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.pipeline import RAGPipeline
from src.errors import RAGError

print("=" * 50)
print("📚 知识库问答系统")
print("   直接输入问题，回车获取答案")
print("   输入 exit / quit / q 或按 Ctrl+C 退出")
print("=" * 50)

print("\n⏳ 正在加载知识库...")
pipeline = RAGPipeline()
print("✅ 加载完成！\n")

while True:
    try:
        question = input("你问> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n再见！")
        break

    if question.lower() in ("exit", "quit", "q"):
        print("再见！")
        break

    if not question:
        continue

    try:
        answer = pipeline.ask(question)
        print(f"\n🤖 {answer}\n")
    except RAGError as exc:
        print(f"❌ {exc.user_message}\n")
    except Exception as exc:
        print(f"❌ 出错了：{exc}\n")