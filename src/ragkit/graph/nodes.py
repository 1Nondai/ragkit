"""
图节点：每个节点只做一件事，输入 state，输出**增量** state。

工程约定（很重要）：
  1. 节点是**纯函数 + 依赖注入**：依赖（检索服务、模型、路由）通过 `Deps` 传入，
     不在节点里 import 全局单例。这样才能在测试里注入内存实现。
  2. 节点只返回自己修改的字段（增量 dict），LangGraph 会自动合并。
  3. 每个节点都写 `timings` 和 `trace`：出问题能直接看出"卡在哪一步、哪一步慢"。
  4. 模型调用一律 try/except + 降级：模型挂了要能给出可接受的结果，而不是 500。
"""

from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragkit.config import Settings, get_settings
from ragkit.graph.prompts import (
    ANSWER_SYSTEM,
    ANSWER_USER,
    GRADE_SYSTEM,
    GRADE_USER,
    REWRITE_SYSTEM,
    REWRITE_USER,
    VERIFY_SYSTEM,
    VERIFY_USER,
    build_messages,
    format_history,
)
from ragkit.graph.router import HybridRouter
from ragkit.llm import ChatModel, ExtractiveLLM, supports_vision
from ragkit.logging_setup import get_logger
from ragkit.multimodal.image_store import image_data_url
from ragkit.retrieval.service import RetrievalService

log = get_logger("graph.nodes")


# ============================================================
# 依赖与历史
# ============================================================


# @dataclass 自动生成 __init__ / __repr__；field(default_factory=...) 用于可变默认值
# （直接写 [] 会被所有实例共享，是经典坑）
@dataclass
class Deps:
    """节点依赖集合（一次构造，多处复用）。"""

    service: RetrievalService
    chat: ChatModel
    router: HybridRouter | None = None
    settings: Settings = field(default_factory=get_settings)
    history: HistoryStore | None = None
    use_llm_judge: bool = True      # 是否用模型做"检索是否相关/答案是否有据"的判断
    # Wiki 增强层（可选）：router 判定是否命中已编译页面，manager 记命中率/写回草稿
    wiki_router: Any = None
    wiki_manager: Any = None
    # chunk_id → wiki 页面标题 的反向索引（惰性构建，避免每次请求都读盘）
    wiki_chunk_index: dict = field(default_factory=dict)
    # 图片根目录（data 根）：生成节点要据此把 image_path 读成 data URL 塞给视觉模型
    image_root: Path | None = None
    # Langfuse 观测汇（可选）：None/active=False 时节点与 run() 全部零开销直通
    trace_sink: Any = None

    @property
    def offline(self) -> bool:
        """离线模式（无真实生成能力）时，跳过所有模型判定，走确定性逻辑。"""
        # 用「chat 是不是离线实现」判断整个系统是否离线：只有这一个判断点，
        # 避免每个节点各看各的配置、各自判断不一致
        return isinstance(self.chat, ExtractiveLLM)


class HistoryStore:
    """进程内多轮历史（演示用；生产应换 Redis / PG，见 docs/05）。"""

    def __init__(self, max_turns: int = 10) -> None:
        self._data: dict[str, list[str]] = {}
        self.max_turns = max_turns

    def get(self, session_id: str) -> list[str]:
        """取某个会话的历史（问题/答案交替存放）。"""
        return list(self._data.get(session_id, []))

    def append(self, session_id: str, question: str, answer: str) -> None:
        """追加一轮问答，并按 max_turns 裁剪最旧的记录。"""
        buf = self._data.setdefault(session_id, [])
        buf.extend([question, answer])
        if len(buf) > self.max_turns * 2:
            # 一把裁到上限，而不是每轮 pop 一条：切片删除一次 O(n)，边加边删更慢也更容易写错
            del buf[: len(buf) - self.max_turns * 2]


# @contextmanager 把生成器变成 with 语法：yield 之前是进入，finally 是退出；
# 用法：with _timed(state, "retrieve"): ...  # 自动记录这段耗时
@contextmanager
def _timed(state: dict[str, Any], name: str):
    """记录节点耗时并写入 state['timings']（毫秒）。"""
    # perf_counter 单调递增，不受系统改时钟、NTP 校时影响；time.time() 会因此算出负数耗时
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = (time.perf_counter() - started) * 1000
        # 写在 finally 里：节点抛异常时这段耗时也要留下，否则排障时看不出哪一步慢、哪一步炸
        state.setdefault("timings", {})[name] = round(elapsed, 2)
        state.setdefault("trace", []).append(name)


# ============================================================
# 节点实现
# ============================================================


def node_route(state: dict[str, Any], deps: Deps) -> dict[str, Any]:
    """路由：判断走知识库 / 闲聊 / 追问。"""
    with _timed(state, "route"):
        # 路由未启用或无路由实例时短路：默认走 kb（安全降级）
        if not deps.settings.graph.enable_route or deps.router is None:
            return {"route": "kb", "trace": state.get("trace", [])}

        # 从 state 取问题，history 取会话上下文（供路由参考）
        question = state.get("question", "")
        history = deps.history.get(state.get("session_id", "default")) if deps.history else []
        decision = deps.router.decide(question, history)

        # 构建增量更新 dict；trace/timings 从 state 拿，保证下游能拿到完整链路信息
        update: dict[str, Any] = {
            "route": decision.route,
            "trace": state.get("trace", []),
            "timings": state.get("timings", {}),
        }

        # 路由命中的 kb_name 只记录到 route_kb 供观测，不当过滤条件用：
        # 存量数据可能没有 kb 标签，直接当过滤条件会查不到任何结果（容易踩坑）
        if decision.kb_name:
            update["route_kb"] = decision.kb_name
        log.info("路由结果: %s（%s）", decision.route, decision.reason)
        return update


def node_wiki(state: dict[str, Any], deps: Deps) -> dict[str, Any]:
    """Wiki 直答：命中已编译知识页就直接结束，不命中把控制权交回检索链路。

    为什么放在"路由之后、改写之前"：
        它是最便宜的一条路——不需要嵌入、不需要检索、不需要生成，一次内存打分就够。
        放在前面命中就省掉整条链路；放在后面等于白花了检索与生成的钱。

    为什么直答不调模型：
        页面是已校订结论，重新生成只会引入幻觉。要润色属于"写作"需求，不是"问答"需求。
    """
    with _timed(state, "wiki"):
        # 初始化增量更新：默认 wiki_hit=False（未命中），让下游能区分"未启用"和"未命中"
        updates: dict[str, Any] = {"trace": state.get("trace", []),
                                   "timings": state.get("timings", {}),
                                   "wiki_hit": False}
        router = deps.wiki_router
        # wiki 未启用或未注入 router 实例：安全降级，不阻断主流程
        if router is None or not getattr(deps.settings.wiki, "enabled", False):
            updates["wiki_reason"] = "wiki 层未启用"
            return updates

        question = state.get("question", "")
        try:
            decision = router.decide(question)
        except Exception as exc:  # noqa: BLE001 - 增强层出错绝不能拖垮主链路
            log.warning("wiki 路由异常，退回检索: %s", exc)
            updates["wiki_reason"] = f"路由异常: {exc}"
            return updates

        # 统计命中率（旁路逻辑）：失败只打 debug 日志，不中断回答
        if deps.wiki_manager is not None:
            try:
                deps.wiki_manager.record_query(decision.hit, decision.slug)
            except Exception as exc:  # noqa: BLE001 - 统计失败不影响回答
                log.debug("wiki 命中统计写入失败: %s", exc)

        # 记录路由得分和原因（供观测用）
        updates["wiki_score"] = round(float(decision.score), 4)
        updates["wiki_reason"] = decision.reason

        # 未命中或无关联页面：把 gate 信息带下去，让后续节点决定是否走检索
        if not decision.hit or decision.page is None:
            updates["wiki_gate"] = decision.gate
            return updates

        # 命中：直接用已编译页面的结论作答，不再走检索链路
        page = decision.page
        # 构建引用列表：取前 5 个 source，格式 "filename#chunk_id"
        citations = [
            {"source": src.split("#")[0], "title": page.title,
             "chunk_id": src.split("#")[-1], "score": round(decision.score, 4)}
            for src in page.sources[:5]
        ] or [{"source": "wiki", "title": page.title, "chunk_id": page.slug,
               "score": round(decision.score, 4)}]
        updates.update(
            {
                "wiki_hit": True,
                "wiki_slug": decision.slug,
                "answer": router.compose_answer(page),
                "citations": citations,
                "grounded": True,
                "confidence": round(decision.score, 3),
            }
        )
        return updates


def node_rewrite(state: dict[str, Any], deps: Deps) -> dict[str, Any]:
    """查询改写/扩展：把一句话变成 N 个互补的检索查询。

    为什么要改写：用户问句往往口语化、带指代词、缺关键词，
    直接拿去检索命中率很低。多查询召回能显著提高召回率（代价是成本翻倍）。
    """
    with _timed(state, "rewrite"):
        question = state.get("question", "")
        count = int(state.get("rewrite_count", 0))
        updates: dict[str, Any] = {"trace": state.get("trace", []),
                                   "timings": state.get("timings", {})}

        # 首次进入：用原问题 + 模型扩展；重试进入：换一批查询
        history = deps.history.get(state.get("session_id", "default")) if deps.history else []
        if deps.offline or count > 0:
            # 离线或重试：用规则做轻量扩展（去停用词 + 提取关键词）
            candidates = _rule_expand(question, count)
        else:
            try:
                raw = deps.chat.invoke(
                    build_messages(
                        REWRITE_SYSTEM.format(n=3),
                        REWRITE_USER.format(history=format_history(history),
                                            question=question, n=3),
                    )
                )
                candidates = [line.strip("- *").strip()
                              for line in (raw or "").splitlines() if line.strip()]
            except Exception as exc:  # noqa: BLE001
                log.warning("查询改写失败，使用原问题: %s", exc)
                candidates = []

        # 改写结果为空时兜底：至少用原问题查（防止模型全返回空行或异常）
        if not candidates:
            candidates = [question]

        # 原问题始终保留（防止模型改写跑偏，出现"改写了反而查不到"）
        if question not in candidates:
            candidates.insert(0, question)

        # rewritten_queries：所有改写后的查询列表；effective_query：实际用于检索的第一条
        updates["rewritten_queries"] = candidates
        updates["effective_query"] = candidates[0]
        # rewrite_count 自增：重试时 count > 0 会走规则扩展分支，换一批查询
        updates["rewrite_count"] = count + 1
        return updates


def _rule_expand(question: str, attempt: int) -> list[str]:
    """规则式扩展（无模型时的兜底）：按标点切分 + 抽取名词性片段。"""
    # 按中英文标点切分句子，取长度 > 3 的片段作为候选查询之一
    parts = [p.strip() for p in re.split(r"[，,。；;？?]", question) if len(p.strip()) > 3]
    # 提取英文/数字/连词符组成的词组（如 "Python3"、"deep-learning"），最多取前 6 个
    words = re.findall(r"[A-Za-z0-9\-\.]+", question)
    # 初始候选：原问题（始终保留）
    candidates = [question]
    # 按标点切分的第一个有效片段
    if parts:
        candidates.append(parts[0])
    # 英文/数字关键词组合
    if words:
        candidates.append(" ".join(words[:6]))
    # 重试时把顺序换一下，制造"不同的查询"以探索不同的召回结果
    if attempt > 0 and len(candidates) > 1:
        candidates = candidates[1:] + candidates[:1]
    # 最多返回 3 个候选（控制检索成本）
    return candidates[:3]


def node_retrieve(state: dict[str, Any], deps: Deps) -> dict[str, Any]:
    """多查询检索 + 结果合并去重。"""
    with _timed(state, "retrieve"):
        # 从 state 取多查询列表（node_rewrite 产出）；没有就用原问题
        queries = state.get("rewritten_queries") or [state.get("question", "")]
        # 权限组前置过滤：有传才过滤（不传 = 不过滤，兼容内部调用与旧数据）
        acl = state.get("user_groups") or None
        seen: dict[str, dict[str, Any]] = {}  # chunk_id → item（去重用）
        hits: list[dict[str, Any]] = []
        elapsed = 0.0

        # 遍历每个查询，分别检索并合并结果
        for q in queries:
            ctx = deps.service.search(q, filters=_filters(state), acl=acl)
            elapsed += ctx.elapsed_ms
            for hit in ctx.hits:
                if hit.chunk_id in seen:
                    # 同一片段被多个查询命中 → 累加分数（多查询投票机制）
                    seen[hit.chunk_id]["score"] = round(
                        seen[hit.chunk_id]["score"] + hit.score, 4
                    )
                    continue
                # 首次命中：构建 item 并加入 seen 和 hits
                item = {
                    "chunk_id": hit.chunk_id,
                    "text": hit.text,
                    "score": round(hit.score, 4),
                    "dense_score": round(hit.dense_score, 4),
                    "sparse_score": round(hit.sparse_score, 4),
                    "source": hit.source,
                    "title": hit.title,
                    "metadata": hit.metadata,
                    "modality": hit.modality,
                    "image_path": hit.image_path,
                    "page": hit.page,
                }
                seen[hit.chunk_id] = item
                hits.append(item)

        # 按累加分数降序排列，取 top_k
        hits.sort(key=lambda x: x["score"], reverse=True)
        top_k = deps.settings.retrieval.top_k
        hits = hits[:top_k]

        # Wiki 作为"摘要层"：把命中挂到它所属的知识页上。
        # 这一步不改变检索结果，只让引用变得可读（"来自《索引类型》这页"比
        # "来自 overview.md 的第 3 段"更像知识，也方便前端跳到整页）。
        if deps.wiki_manager is not None and getattr(deps.settings.wiki, "enabled", False):
            # 惰性构建反查索引：第一次用到才读盘；用空 dict 当「还没建」的标记，省掉一个额外的布尔位
            if not deps.wiki_chunk_index:
                try:
                    deps.wiki_chunk_index.update(deps.wiki_manager.chunk_page_index())
                except Exception as exc:  # noqa: BLE001 - 增强层失败不影响检索
                    log.debug("wiki 反查索引构建失败: %s", exc)
            for item in hits:
                # 只挂标题、不动结果：让引用可读（来自《索引类型》），但不影响召回排序
                item["wiki_title"] = deps.wiki_chunk_index.get(item["chunk_id"], "")

        # 拼接 context 供模型生成使用；编号从 1 开始，与 hits 顺序一致
        context = "\n\n".join(
            f"[{i}] 来源: {h['source']}{(' · ' + h['title']) if h['title'] else ''}\n{h['text']}"
            # 编号从 1 开始且与 hits 顺序一致：模型正文里写 [2] 时，前端才对应得上 citations[1]
            for i, h in enumerate(hits, start=1)
        )
        log.info("检索完成: %d 条命中（查询数=%d）", len(hits), len(queries))
        return {
            "hits": hits,
            "context": context,
            "retrieval_elapsed_ms": round(elapsed, 2),
            "trace": state.get("trace", []),
            "timings": state.get("timings", {}),
        }


def _filters(state: dict[str, Any]) -> dict[str, Any] | None:
    """只有**显式指定**的 kb_name 才会变成过滤条件（见 node_route 的注释）。"""
    # 从 state 取显式指定的 kb_name（调用方传进来的，不是路由猜的）
    kb = state.get("kb_name")
    # 只有显式指定才过滤：这样存量数据（没 kb 标签）不会被误杀
    return {"kb": kb} if kb else None


def node_grade(state: dict[str, Any], deps: Deps) -> dict[str, Any]:
    """评估检索结果是否"够用"，决定生成 / 改写重试 / 直接说没有。"""
    with _timed(state, "grade"):
        hits = state.get("hits", [])
        question = state.get("question", "")
        updates: dict[str, Any] = {"trace": state.get("trace", []),
                                   "timings": state.get("timings", {})}

        # 没命中就直接判「无依据」：这里是最便宜的判断点，不必再花一次模型调用
        if not hits:
            updates["grounded"] = False
            updates["confidence"] = 0.0
            return updates

        # 离线模式或禁用模型判定时：用关键词命中做确定性判定
        if deps.offline or not deps.use_llm_judge:
            # 确定性判定：看命中片段里是否出现问题的关键词
            score = _keyword_grounding(question, hits)
            updates["confidence"] = round(score, 3)
            updates["grounded"] = score >= deps.settings.graph.min_grounded_score
            return updates

        # 模型判定：只判前 3 条（成本可控，top3 之外的命中几乎进不了答案）
        yes = 0
        for hit in hits[:3]:
            try:
                raw = deps.chat.invoke(
                    build_messages(GRADE_SYSTEM,
                                   GRADE_USER.format(document=hit["text"][:1500],
                                                     question=question))
                )
                # 只看有没有 yes，不解析 JSON：模型经常在 yes 后面补一句理由，包含判断比结构解析稳
                if "yes" in (raw or "").lower():
                    yes += 1
            except Exception as exc:  # noqa: BLE001
                log.warning("相关性判定失败: %s", exc)
        # 除以实际判定的条数而不是固定 3：命中只有 2 条时除以 3 会人为压低置信度
        ratio = yes / min(3, len(hits))
        updates["confidence"] = round(ratio, 3)
        updates["grounded"] = ratio >= deps.settings.graph.min_grounded_score
        return updates


# 中文虚词/停用字：由它们构成的双字片段不算"内容关键词"
_STOP_CHARS = set("的是了么呢吗我你他它这那有什么如和对与及在为就都也很要会能可以到把被从向")
_EN_STOPWORDS = {"the", "is", "a", "an", "of", "to", "in", "for", "on", "and", "or", "what"}


def _content_terms(text: str) -> set:
    """抽取"内容词"：英文/数字词（去停用词）+ 非虚词构成的中文双字片段。"""
    # 抽取英文/数字词（长度 >= 2），去掉英文停用词
    terms = {
        t for t in re.findall(r"[a-z0-9]{2,}", (text or "").lower())
        if t not in _EN_STOPWORDS
    }
    # 抽取中文双字片段：两个相邻汉字，且都不是虚词
    terms |= {
        text[i:i + 2]
        for i in range(len(text or "") - 1)
        if all("\u4e00" <= c <= "\u9fff" for c in text[i:i + 2])
        # 双字里只要有一个是虚词就丢掉：这样「是的」「么呢」这类组合不会混进内容词
        and not (text[i] in _STOP_CHARS or text[i + 1] in _STOP_CHARS)
    }
    return terms


def _keyword_grounding(question: str, hits: list[dict[str, Any]]) -> float:
    """词面覆盖率（离线判定用）：问句内容词在 top-3 命中文本（合集）中出现的比例。

    为什么取"合集"而不是"单条最高"：
        一个问题往往横跨多段文档，取合集才符合"这些片段合起来能不能回答"的真实判断。
    """
    terms = _content_terms(question)
    if not terms:
        # 问句里没有任何内容词（全是虚词），无法判断依据性 —— 按"没有依据"处理，
        # 让流程走到"未检索到/请补充说明"，也好过凭空给一段答案
        return 0.0
    # 用 top3 的合集而不是单条最高分：一个问题常横跨多段，要判的是「这些片段合起来够不够」
    union = " ".join((h.get("text") or "") for h in hits[:3]).lower()
    return sum(1 for t in terms if t in union) / len(terms)


def _vision_messages(
    system_text: str,
    user_text: str,
    hits: list[dict[str, Any]],
    image_root: Path | None,
) -> list[dict] | None:
    """把命中里的图片块转成 OpenAI 多模态消息。

    返回 None 的情况（调用方回纯文本路径）：没配 image_root /
    没有带 image_path 的命中 / 图片文件全部读不出来。
    最多带 3 张图（按命中顺序），同一张图只带一次。
    """
    # 没有图片根目录就直接回纯文本：后面每张图都要读盘，先把无效配置挡掉
    if not image_root:
        return None
    image_parts: list[dict] = []
    # 同一页的多个块可能指向同一张图，去重后只带一次
    seen: set[str] = set()
    # 最多带 3 张图：视觉模型按图计费，图太多还会稀释文字指令、让回答跑偏
    for h in hits[:3]:
        rel = h.get("image_path") or ""
        if not rel or rel in seen:
            continue
        data_url = image_data_url(Path(image_root) / rel)
        if data_url is None:
            continue
        seen.add(rel)
        image_parts.append({"type": "image_url", "image_url": {"url": data_url}})
    if not image_parts:
        return None
    user_content: list[dict] = [{"type": "text", "text": user_text}]
    user_content.append(
        # 这句说明必须有：不加的话模型会把图当成「用户随手发的」，回答就偏离文档内容了
        {"type": "text", "text": "附：以下图片来自检索命中的文档页，回答时结合图片内容。"}
    )
    user_content.extend(image_parts)
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_content},
    ]


def node_generate(state: dict[str, Any], deps: Deps) -> dict[str, Any]:
    """生成答案（带引用）。"""
    with _timed(state, "generate"):
        question = state.get("question", "")
        context = state.get("context", "")
        updates: dict[str, Any] = {"trace": state.get("trace", []),
                                   "timings": state.get("timings", {})}

        if not context.strip():
            updates["answer"] = (
                "未在知识库中检索到相关内容，无法作答。\n"
                "建议：补充该主题的文档后重新入库，或换一种说法描述问题。"
            )
            updates["grounded"] = False
            return updates

        # 把 token 上限折成「大约多少字」写进提示词：模型对 token 没概念，对「最多 N 字」有；除以 2 是 token→汉字的经验折算
        max_words = deps.settings.llm.max_tokens // 2
        system_text = ANSWER_SYSTEM.format(max_words=max_words)
        user_text = ANSWER_USER.format(context=context, question=question)
        # 纯文本 prompt 先备好：视觉调用失败时直接用它，不用重建
        prompt = build_messages(system_text, user_text)  # 单字符串，纯文本路径用
        vision_messages = _vision_messages(
            system_text, user_text, state.get("hits", []), deps.image_root
        ) if supports_vision(deps.chat) else None
        try:
            if vision_messages is not None:
                try:
                    answer = deps.chat.invoke_messages(vision_messages)
                except Exception as exc:  # noqa: BLE001
                    # 视觉调用失败（比如配的是纯文本模型）：降级回纯文本，
                    # 宁可丢图也不能丢答案
                    # 内层只降级、不放弃：外层还留着一次机会——通常失败原因是「这个模型不支持多模态」
                    log.warning("视觉生成失败，降级纯文本: %s", exc)
                    answer = deps.chat.invoke(prompt)
            else:
                answer = deps.chat.invoke(prompt)
        except Exception as exc:  # noqa: BLE001
            log.error("生成失败: %s", exc)
            # 兜底文案要是人话、不带堆栈；异常同时写进 errors，接口里还能查到细节
            answer = "抱歉，生成服务暂时不可用，请稍后重试。"
            updates.setdefault("errors", []).append(f"generate: {exc}")

        updates["answer"] = (answer or "").strip()
        updates["citations"] = [
            {"source": h["source"], "title": h.get("wiki_title") or h["title"],
             "chunk_id": h["chunk_id"], "score": h["score"],
             "image_path": h.get("image_path", "")}
            # 引用只取前 5 条：和答案正文实际引用的编号范围一致，多了纯属噪声
            for h in state.get("hits", [])[:5]
        ]
        if deps.history:
            # 历史在生成节点里写，而不是 API 层：CLI、接口、直接调用图都会记录，
            # 不会出现「只有走 HTTP 才有上下文」这种分裂行为
            deps.history.append(state.get("session_id", "default"), question, updates["answer"])
        return updates


def node_verify(state: dict[str, Any], deps: Deps) -> dict[str, Any]:
    """生成后校验：答案是否有依据（幻觉检查）。"""
    with _timed(state, "verify"):
        updates: dict[str, Any] = {"trace": state.get("trace", []),
                                   "timings": state.get("timings", {})}
        answer = state.get("answer", "")
        context = state.get("context", "")

        # 重生成计数必须在这里递增：LangGraph 的条件边靠它判断"还能不能重试"。
        # 忘了递增 = 计数永远为 0 = 图一直在 generate/verify 之间打转（本项目踩过）。
        retries = int(state.get("generate_retry", 0))

        # 用「前 12 个字里出现『未』」识别那句兜底话术：比全字符串相等宽容，文案改几个字也不会漏判
        if not answer or "未" in answer[:12]:
            updates["grounded"] = False
            updates["generate_retry"] = retries + 1
            return updates

        if deps.offline or not deps.use_llm_judge:
            updates["grounded"] = bool(context.strip())
            if not updates["grounded"]:
                updates["generate_retry"] = retries + 1
            return updates

        try:
            raw = deps.chat.invoke(
                build_messages(VERIFY_SYSTEM,
                               VERIFY_USER.format(context=context[:4000], answer=answer))
            )
            # 模型爱在 JSON 前后加解释，先把花括号那段抠出来再解析
            match = re.search(r"\{.*\}", raw or "", re.S)
            data = json.loads(match.group(0)) if match else {}
            # 字段缺失时默认「通过」：宁可放过一次，也不要把正常答案判成幻觉，导致无谓重生成
            updates["grounded"] = bool(data.get("grounded", True))
            if not updates["grounded"]:
                reason = str(data.get("reason", ""))
                updates.setdefault("warnings", []).append(f"幻觉检查未通过: {reason}")
                updates["generate_retry"] = retries + 1
        except Exception as exc:  # noqa: BLE001
            # 校验自己挂了就按通过处理：校验是增强环节，不能因为它失败让用户拿不到答案
            log.warning("幻觉校验失败，按通过处理: %s", exc)
            updates["grounded"] = True
        return updates


def node_chitchat(state: dict[str, Any], deps: Deps) -> dict[str, Any]:
    """闲聊直答：不进检索，省延迟省成本。"""
    with _timed(state, "chitchat"):
        return {
            "answer": "你好，我是企业知识库助手。可以问我产品、运维、故障相关的问题。",
            "grounded": True,
            "confidence": 1.0,
            "trace": state.get("trace", []),
            "timings": state.get("timings", {}),
        }


def node_clarify(state: dict[str, Any], deps: Deps) -> dict[str, Any]:
    """追问：问题缺实体时引导用户补充，避免无效检索。"""
    with _timed(state, "clarify"):
        return {
            "answer": "这个问题缺少关键对象（比如产品型号、模块名、报错码），"
                      "补充说明后我可以更准确地检索。",
            "grounded": False,
            "confidence": 0.0,
            "trace": state.get("trace", []),
            "timings": state.get("timings", {}),
        }