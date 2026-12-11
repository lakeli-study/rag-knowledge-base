"""
CLI 入口。

用法：
    python main.py build          # 从 data/raw 建立向量索引
    python main.py ask "问题"     # 基于文档问答

第 6 天：所有可预期异常统一捕获，给终端用户清晰提示，不抛裸 traceback。
需要排查细节时加 --verbose 显示完整日志。
"""
from __future__ import annotations

import argparse
import logging
import sys

import config
from src.errors import RAGError


def setup_logging(verbose: bool = False) -> None:
    """配置日志。verbose 模式降到 DEBUG 便于排查。"""
    level = logging.DEBUG if verbose else config.LOG_LEVEL
    logging.basicConfig(level=level, format=config.LOG_FORMAT)


def cmd_build(args: argparse.Namespace) -> None:
    """执行建索引命令。"""
    from src.pipeline import RAGPipeline

    pipeline = RAGPipeline()
    count = pipeline.build_index()
    if count:
        print(f"✅ 索引建立完成，共入库 {count} 个片段。")
    else:
        print("⚠️ 没有生成任何片段，请检查 data/raw/ 下是否有可处理的文档。")


def cmd_ask(args: argparse.Namespace) -> None:
    """执行问答命令。"""
    from src.errors import RAGError

    # 边界：空白提问给出专门提示，而不是走检索后返回文档拒答话术
    if not args.question or not args.question.strip():
        raise RAGError(
            "用户提问为空",
            "提问不能为空，请输入具体问题后再试（例如：python main.py ask \"RAG 是什么？\"）。",
        )

    from src.pipeline import RAGPipeline

    pipeline = RAGPipeline()
    answer = pipeline.ask(args.question)
    print(f"\n问题：{args.question}\n回答：{answer}\n")


def main() -> None:
    """CLI 主入口：统一捕获业务异常，输出友好提示。"""
    # 先解析出 verbose（在子命令解析前简单扫描），确保日志级别尽早生效
    verbose = "--verbose" in sys.argv
    setup_logging(verbose=verbose)

    parser = argparse.ArgumentParser(description="RAG 知识库问答系统")
    parser.add_argument("--verbose", action="store_true", help="显示详细日志（排查问题用）")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("build", help="从 data/raw 建立向量索引")

    ask_parser = subparsers.add_parser("ask", help="基于文档问答")
    ask_parser.add_argument("question", help="用户提问（为空或纯空白会提示重新输入）")

    args = parser.parse_args()

    handler = cmd_build if args.command == "build" else cmd_ask
    try:
        handler(args)
    except RAGError as exc:
        # 已知业务异常：显示用户友好提示 + 记录技术细节到日志
        logging.debug("异常详情：%s", exc.detail)
        print(f"❌ {exc.user_message}")
        if verbose:
            print(f"   （技术细节：{exc.detail}）")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n⚠️ 操作已取消。")
        sys.exit(130)
    except Exception as exc:
        # 兜底：未预期异常不向终端暴露 traceback。
        # 用 debug 级别记录：普通模式只保留简短提示；--verbose 时日志才会带堆栈。
        logging.debug("未预期的错误：%s", exc, exc_info=verbose)
        print(f"❌ 发生未预期的错误：{exc}")
        print("   如需排查细节，请加 --verbose 参数重试。")
        sys.exit(1)


if __name__ == "__main__":
    main()
