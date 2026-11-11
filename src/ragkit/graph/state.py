"""
图的状态定义。

设计原则：
  - **状态要小**：只放跨节点需要的数据，中间产物能不放就不放；
  - **可观测字段内建**：`timings` / `trace` / `attempts` 直接写在状态里，
    这样每个节点都能追加耗时与轨迹，排查时不用翻日志猜；
  - **用 TypedDict 而不是 pydantic**：LangGraph 对 TypedDict 的支持最成熟，
    且少了校验开销（校验放在 API 边界做，不放图内部）。
"""

from __future__ import annotations

from typing import Any, TypedDict

# 最大重写次数（防死循环的最后一道保险）
MAX_REWRITE_ATTEMPTS = 3


# TypedDict：给普通 dict 加类型标注（运行时还是 dict，不做校验）；
# total=False = 这些字段都可以不出现
class RAGState(TypedDict, total=False):
    """RAG 图的状态。所有字段都是可选的（节点按需读写）。"""

    # ---- 输入 ----
    question: str                       # 原始问题
    session_id: str                     # 会话 ID（用于多轮历史）
    user_id: str
    kb_name: str | None              # **显式**指定知识库（会变成过滤条件）
    route_kb: str | None             # 路由自动判定的知识库（仅观测，不过滤）
    user_groups: list[str] | None    # 调用方权限组（检索时按 acl 前置过滤）

    # ---- 查询处理 ----
    rewritten_queries: list[str]        # 改写/扩展后的查询列表
    effective_query: str                # 实际用于检索的查询
    rewrite_count: int                  # 已改写次数
    route: str                          # 路由结果：kb / chitchat / clarify

    # ---- Wiki 增强层（可选） ----
    wiki_hit: bool                      # 是否命中已编译知识页（命中则跳过检索与生成）
    wiki_slug: str | None
    wiki_score: float
    wiki_gate: str                      # 被哪道质量门拦下：score/confidence/contested/stale
    wiki_reason: str

    # ---- 检索 ----
    hits: list[dict[str, Any]]          # 检索命中（序列化后的 SearchHit）
    context: str                        # 拼好的上下文文本
    citations: list[dict[str, Any]]     # 引用列表
    retrieval_elapsed_ms: float
    degraded: bool                      # 是否走了降级路径

    # ---- 生成 ----
    answer: str
    grounded: bool                      # 答案是否有检索依据
    confidence: float
    generate_retry: int                 # 已重生成次数（幻觉校验未通过时递增）

    # ---- 观测 ----
    timings: dict[str, float]           # 各节点耗时(ms)
    trace: list[str]                    # 节点执行轨迹
    errors: list[str]
    warnings: list[str]


def new_state(question: str, *, session_id: str = "default", user_id: str = "anonymous",
              kb_name: str | None = None,
              groups: list[str] | None = None) -> RAGState:
    """构造初始状态（不要直接写 dict 字面量，容易漏字段）。"""
    return RAGState(
        question=question,
        session_id=session_id,
        user_id=user_id,
        kb_name=kb_name,
        user_groups=groups,
        route_kb=None,
        wiki_hit=False,
        wiki_slug=None,
        wiki_score=0.0,
        wiki_gate="",
        wiki_reason="",
        rewritten_queries=[],
        effective_query=question,
        rewrite_count=0,
        route="",
        hits=[],
        context="",
        citations=[],
        retrieval_elapsed_ms=0.0,
        degraded=False,
        answer="",
        grounded=False,
        confidence=0.0,
        generate_retry=0,
        timings={},
        trace=[],
        errors=[],
        warnings=[],
    )
