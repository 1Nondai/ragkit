"""
日志配置。

原实现里 `log_utils` 提供了 logger，但模块间 print 与 log 混用，
线上出问题时一半输出在 stdout、一半在日志文件里，排查要两边拼。
这里统一：在一处配置、一处出口，并允许用环境变量调级别。
"""

from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False  # 日志是否已初始化，配置完了就是 True

# 默认格式：时间 + 级别 + 模块 + 消息。刻意不带颜色（日志文件里颜色是噪声）

_DEFAULT_FMT = "%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s"
_DEFAULT_DATE = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: str | None = None, *, force: bool = False) -> logging.Logger:
    """初始化根 logger（幂等）。

    Args:
        level: 级别；None 时读 RAG_LOG_LEVEL，默认 INFO。
        force: 是否强制重建 handler（测试里改级别时用）。
    """
    global _CONFIGURED  # global：声明使用全局变量 _CONFIGURED

    if _CONFIGURED and not force:
        return logging.getLogger("ragkit")  #获取ragkit的logger

    level_name = (level or os.environ.get("RAG_LOG_LEVEL", "INFO")).upper()
    numeric = getattr(logging, level_name, logging.INFO)

    root = logging.getLogger()
    root.setLevel(numeric)
    if force:
        for h in list(root.handlers):
            root.removeHandler(h)

    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_DEFAULT_FMT, datefmt=_DEFAULT_DATE))
        root.addHandler(handler)

    # 第三方库太吵：只在 WARNING 以上才让它们说话
    for noisy in ("httpx", "httpcore", "openai", "urllib3", "pymilvus"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True
    return logging.getLogger("ragkit")


def get_logger(name: str) -> logging.Logger:
    """取 logger（会顺带完成初始化）。"""
    setup_logging()
    return logging.getLogger(name if name.startswith("ragkit") else f"ragkit.{name}")
