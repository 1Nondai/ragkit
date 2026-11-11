"""
图编排：把节点串成 Corrective / Adaptive RAG 流程。

流程（对应 docs/04 的图）：
    route ──chitchat──> chitchat ──> END
      └──clarify────> clarify ───> END
      └──kb────────> rewrite ──> retrieve ──> grade
                          ▲                      │
                          │  不够用且未达上限 ────┘
                          │                      └──够用/达上限──> generate ──> verify ──> END

两个必须讲清楚的设计点：
  - **循环必须有上限**：`max_rewrite` 控制改写重试次数。
    自我纠正型 RAG 天然是循环图，没有上限就是"成本和延迟的出血点"。
  - **降级优先于失败**：检索为空、模型超时、判定异常，都要走到"给用户一个说法"
    而不是抛异常。RAG 系统的可用性比完美答案更重要。
"""

from __future__ import annotations

from functools import partial
from typing import Any

from ragkit.graph.nodes import (
    Deps,
    node_chitchat,
    node_clarify,
    node_generate,
    node_grade,
    node_retrieve,
    node_rewrite,
    node_route,
    node_verify,
    node_wiki,
)
from ragkit.graph.state import RAGState, new_state
from ragkit.logging_setup import get_logger

log = get_logger("graph.builder")


def _trace_wrapped(name: str, fn, deps: Deps):
    """把节点包一层观测 span；未启用观测时零开销直通。

    只在图编译处包一次，节点函数本身对观测零感知——
    sink 不存在或 active=False 时与不包装完全等价（一行判断的开销）。
    """
    sink = getattr(deps, "trace_sink", None)

    def wrapper(state: dict[str, Any]):
        if sink is None or not getattr(sink, "active", False):
            return fn(state, deps)
        with sink.node_span(name):
            return fn(state, deps)

    return wrapper

# 顺序执行器用它表示流程结束（与 langgraph 的 END 对齐）
# 自己定一个结束标记：SimpleRunner 复用同一批条件边函数，
# 不定义就没法和 langgraph 的 END 共用返回值
END = "__end__"


# ============================================================
# 条件边
# ============================================================


def route_next(state: dict[str, Any]) -> str:
    """路由后的分支：闲聊/追问直连，其余先试 wiki 再走检索。"""
    route = state.get("route") or "kb"
    if route == "chitchat":
        return "chitchat"
    if route == "clarify":
        return "clarify"
    return "wiki"


def wiki_next(state: dict[str, Any]) -> str:
    """wiki 命中就结束（已由 wiki 节点填好答案），未命中回检索链路。"""
    return END if state.get("wiki_hit") else "rewrite"


def grade_next(state: dict[str, Any], max_rewrite: int = 2) -> str:
    """检索质量评估后的分支：够用就生成，不够用且没到上限就改写重试。"""
    if state.get("grounded"):
        return "generate"
    # 用「已经改写几次」而不是「循环几圈」来控制：重生成用的是另一个计数器，
    # 两个回环各自计数才不会互相干扰
    if int(state.get("rewrite_count", 0)) < max_rewrite:
        log.info("检索结果不足，触发第 %d 次改写重试", state.get("rewrite_count", 0) + 1)
        return "rewrite"
    return "generate"          # 上限到了也要生成（生成节点会给出"未检索到"的兜底答复）


def verify_next(state: dict[str, Any], max_retry: int = 1) -> str:
    """幻觉校验后的分支：不通过且还有重试额度就重生成。"""
    if state.get("grounded"):
        return END
    retries = int(state.get("generate_retry", 0))
    if retries < max_retry:
        return "generate"
    return END


# ============================================================
# LangGraph 编译
# ============================================================


def build_graph(deps: Deps):
    """编译 LangGraph 图；langgraph 不可用时回落到顺序执行器（保证可运行）。"""
    try:
        # 惰性导入放在函数里：没装 langgraph 的机器 import 本模块不会失败，只是 build 时回落
        from langgraph.graph import END as LG_END
        from langgraph.graph import StateGraph
    except Exception as exc:  # noqa: BLE001
        log.warning("langgraph 不可用，回落到顺序执行器: %s", exc)
        return SimpleRunner(deps)

    max_rewrite = deps.settings.graph.max_rewrite
    max_retry = deps.settings.graph.max_generate_retry

    # 必须用 TypedDict 作为 schema：
    # 若传 dict，LangGraph 会把节点返回值当作"整个 state 覆盖"，
    # 前一个节点写的字段会被后一个节点抹掉（典型症状：question 丢了、检索永远 0 命中）。
    graph = StateGraph(RAGState)
    # partial 先把 deps 固定住：LangGraph 只传 state，而节点签名是 (state, deps)
    # 每个节点外再包一层观测 span（未启用观测时包装是零开销直通）
    graph.add_node("route", _trace_wrapped("route", node_route, deps))
    graph.add_node("rewrite", _trace_wrapped("rewrite", node_rewrite, deps))
    graph.add_node("retrieve", _trace_wrapped("retrieve", node_retrieve, deps))
    graph.add_node("grade", _trace_wrapped("grade", node_grade, deps))
    graph.add_node("generate", _trace_wrapped("generate", node_generate, deps))
    graph.add_node("verify", _trace_wrapped("verify", node_verify, deps))
    graph.add_node("wiki", _trace_wrapped("wiki", node_wiki, deps))
    graph.add_node("chitchat", _trace_wrapped("chitchat", node_chitchat, deps))
    graph.add_node("clarify", _trace_wrapped("clarify", node_clarify, deps))

    graph.set_entry_point("route")
    graph.add_conditional_edges(
        "route", route_next,
        # 这个映射必须覆盖分支函数所有可能返回值：漏一个 key 不会在编译期报错，
        # 而是运行到那个分支时直接 KeyError
        {"chitchat": "chitchat", "clarify": "clarify", "wiki": "wiki"},
    )
    graph.add_conditional_edges("wiki", wiki_next, {END: END, "rewrite": "rewrite"})
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade", partial(grade_next, max_rewrite=max_rewrite),
        {"rewrite": "rewrite", "generate": "generate"},
    )
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges(
        "verify", partial(verify_next, max_retry=max_retry),
        {"generate": "generate", LG_END: LG_END},
    )
    graph.add_edge("chitchat", LG_END)
    graph.add_edge("clarify", LG_END)

    return graph.compile()


# ============================================================
# 回落执行器（无 langgraph 时也能跑完整流程）
# ============================================================


class SimpleRunner:
    """顺序执行器：复现同样的控制流，不依赖 langgraph。

    存在的意义：langgraph 是重依赖（装一次要拉一堆包），
    CI 或精简环境里可能没有。有它就能保证"至少能跑通"。
    """

    def __init__(self, deps: Deps) -> None:
        self.deps = deps

    def _step(self, name: str, fn, state: dict[str, Any]) -> dict[str, Any]:
        """顺序执行一个节点；与 build_graph 一样在观测启用时包一层 span。"""
        sink = getattr(self.deps, "trace_sink", None)
        if sink is None or not getattr(sink, "active", False):
            return fn(state, self.deps)
        with sink.node_span(name):
            return fn(state, self.deps)

    def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        """复现同一套控制流：路由 → wiki → 改写/检索循环 → 生成/校验循环。"""
        # 先拷一份：langgraph 不会就地改原 dict，回落执行器也必须保持这个语义，
        # 否则调用方传进来的 state 会被悄悄改坏
        state = dict(state)
        max_rewrite = self.deps.settings.graph.max_rewrite
        max_retry = self.deps.settings.graph.max_generate_retry

        state.update(self._step("route", node_route, state))
        branch = route_next(state)
        if branch == "chitchat":
            state.update(self._step("chitchat", node_chitchat, state))
            return state
        if branch == "clarify":
            state.update(self._step("clarify", node_clarify, state))
            return state

        # wiki 直答（默认关闭；未命中直接继续原链路）
        state.update(self._step("wiki", node_wiki, state))
        if state.get("wiki_hit"):
            return state

        # +1 是因为第一次检索不算「重试」：要跑 1 次首查 + max_rewrite 次改写
        for _ in range(max_rewrite + 1):
            state.update(self._step("rewrite", node_rewrite, state))
            state.update(self._step("retrieve", node_retrieve, state))
            state.update(self._step("grade", node_grade, state))
            if grade_next(state, max_rewrite) == "generate":
                break

        # 局部再数一遍重试：verify 节点里的 generate_retry 是给条件边看的，
        # 这里用独立变量，避免两处计数互相污染
        retries = 0
        while True:
            state.update(self._step("generate", node_generate, state))
            state.update(self._step("verify", node_verify, state))
            if state.get("grounded") or retries >= max_retry:
                break
            retries += 1
            state["generate_retry"] = retries
        return state


def run(question: str, deps: Deps, *, session_id: str = "default",
        kb_name: str | None = None, groups: list[str] | None = None,
        compiled=None) -> dict[str, Any]:
    """一次问答的完整入口。

    用法：state = run("Milvus 是什么", deps)
          state["answer"] / state["citations"] / state["timings"]

    groups：调用方所属权限组，检索时按块的 acl 做前置过滤（不传 = 不过滤）。
    """
    # 允许传入已编译的图：API 里编译一次、所有请求复用，编译本身并不便宜
    app = compiled or build_graph(deps)
    state = dict(new_state(question, session_id=session_id, kb_name=kb_name, groups=groups))

    # 观测集成点（全项目仅此一处）：request_span 期间执行整张图，
    # 节点 span 由 _trace_wrapped/_step 自动挂到根 span 下面
    sink = getattr(deps, "trace_sink", None)
    if sink is None or not getattr(sink, "active", False):
        return app.invoke(state)

    with sink.request_span(state):
        try:
            result = app.invoke(state)
        except Exception as exc:  # noqa: BLE001 - 记录 ERROR 后原样抛出，不吞业务异常
            sink.record_error(exc)
            raise
        sink.record_result(result)
        return result
