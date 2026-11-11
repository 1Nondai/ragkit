"""
检索服务：把"向量库 + embedding + 重排"封成一个入口。

为什么要这层：上层（图 / API）不该知道用的是 Milvus 还是内存、
要不要重排、分数阈值是多少。所有策略集中在 `RetrievalService`，
换实现只改构造参数，业务代码零改动。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ragkit.embeddings import Embeddings
from ragkit.logging_setup import get_logger
from ragkit.retrieval.protocol import SearchHit, VectorStore
from ragkit.retrieval.rerank import Reranker, build_reranker

log = get_logger("retrieval.service")


@dataclass
class RetrievedContext:
    """一次检索的结果 + 给模型用的上下文文本。"""

    query: str
    hits: list[SearchHit] = field(default_factory=list)
    elapsed_ms: float = 0.0
    strategy: str = "hybrid+rrf"
    degraded: bool = False          # 是否走了降级（例如重排不可用）

    @property
    def hit_count(self) -> int:
        """命中条数。"""
        return len(self.hits)

    def context_text(self, max_chars: int = 6000) -> str:
        """拼上下文：带引用标记，且控制总长度。

        为什么要带引用：让模型在回答时知道自己引用了哪一段，
        既降低幻觉，也让前端能把"依据"展示给用户（可核查）。
        """
        parts: list[str] = []
        used = 0
        for i, hit in enumerate(self.hits, start=1):
            block = f"[{i}] 来源: {hit.citation()}\n{hit.text}"
            # 逐块累加、超了就停，而不是"拼完再截断"：截断会把最后一段切一半，
            # 模型看到半句话比看不到更容易编
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)

    def citations(self) -> list[dict[str, Any]]:
        """按 (来源, 标题) 去重后的引用列表。"""
        out = []
        seen = set()
        for hit in self.hits:
            # 按 (来源, 标题) 去重而不是按 chunk_id：同一节被切成 3 块时，
            # 用户只想看到一条"某文档某节"的引用，不是三条
            key = (hit.source, hit.title)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "source": hit.source,
                    "title": hit.title,
                    "chunk_id": hit.chunk_id,
                    # 4 位小数就够：RRF 分数是 1/(k+rank) 量级，再多位对用户没意义，只让响应变大
                    "score": round(hit.score, 4),
                }
            )
        return out


class RetrievalService:
    """检索门面。"""

    def __init__(
        self,
        store: VectorStore,
        embeddings: Embeddings,
        *,
        top_k: int = 5,
        candidate_multiplier: int = 4,
        score_threshold: float = 0.0,
        rrf_k: int = 60,
        filter_category: str | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.store = store
        self.embeddings = embeddings
        self.top_k = top_k
        self.candidate_multiplier = candidate_multiplier
        self.score_threshold = score_threshold
        self.rrf_k = rrf_k
        self.filter_category = filter_category
        # 允许外部注入：测试塞 NoopReranker，生产按配置造；不传就用 build_reranker() 的默认策略
        self.reranker = reranker or build_reranker()

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: dict[str, object] | None = None,
        acl: Sequence[str] | None = None,
    ) -> RetrievedContext:
        """执行一次检索。

        Args:
            acl: 调用方（用户）所属权限组。传入时作为**前置过滤**下发到向量库
                （先过滤后算相似度），而不是召回后再筛——后筛会把 top_k 筛空，
                且命中率在库端已经打折。
        """
        started = time.perf_counter()
        query = (query or "").strip()
        if not query:
            # 空查询直接返回：不拦的话会拿零向量去搜，返回一堆随机块，比没结果更糟
            return RetrievedContext(query=query)

        k = top_k or self.top_k
        merged: dict[str, object] = dict(filters or {})
        if self.filter_category and "category" not in merged:
            merged["category"] = self.filter_category
        # acl 列表值走 store 的集合过滤分支（Milvus: json_contains_any / 内存: 交集）
        if acl:
            merged["acl"] = list(acl)
        filters = merged or None

        vector = self.embeddings.embed_query(query)
        # 先多召回 4 倍再截断：只召回 k 条的话，重排再好也只能在这 k 条里排，
        # 真正相关的第 k+1 条根本进不来。max(...) 防 candidate_multiplier 配成 0
        candidates_k = max(k * self.candidate_multiplier, k)

        hits = self.store.search(
            query_text=query,
            query_vector=vector,
            top_k=candidates_k,
            filters=filters,
            rrf_k=self.rrf_k,
        )

        # 分数阈值：低于阈值的候选直接丢（宁可少给，也不给噪声）
        # 默认 0 = 不过滤：RRF 后的分数尺度取决于 rrf_k，给不出一个通用阈值，
        # 强行设默认值会把正常结果全过滤光
        if self.score_threshold > 0:
            hits = [h for h in hits if h.score >= self.score_threshold]

        # 记录重排前顺序：日志里能对比“重排到底动了哪几条”
        before = [h.chunk_id for h in hits]
        hits = self.reranker.rerank(query, hits, top_n=k)
        # 召回有候选、重排后一条不剩：标成降级，让上层知道"问题出在重排环节"
        degraded = bool(before) and not hits

        elapsed = (time.perf_counter() - started) * 1000
        log.info(
            "检索完成: query=%r 命中=%d/%d 耗时=%.1fms", query[:40], len(hits), len(before), elapsed
        )
        return RetrievedContext(
            query=query, hits=hits, elapsed_ms=round(elapsed, 2), degraded=degraded
        )

    def search_many(self, queries: Sequence[str], **kwargs) -> list[RetrievedContext]:
        """多个 query 并行检索（改写的几个变体）。

        为什么并行：串行时 N 个变体就是 N 次 embedding + N 次向量查询的累加，
        典型 3 个变体 3×8ms；并行后接近单个的耗时。结果顺序与入参保持一致
        （pool.map 保序），上层拿到的仍是「第 i 个变体 → 第 i 份结果」。
        """
        queries = list(queries)
        if len(queries) <= 1:
            return [self.search(q, **kwargs) for q in queries]
        # 上限 4 个并发：embedding 服务一般有 QPS 限制，开太多会集体 429，反而更慢
        workers = min(len(queries), 4)
        # 线程池：pool.map 保持输入顺序并发执行；with 退出时自动等所有任务结束
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="recall") as pool:
            return list(pool.map(lambda q: self.search(q, **kwargs), queries))

    def search_image(
        self,
        image_bytes: bytes,
        top_k: int | None = None,
        *,
        filters: dict[str, object] | None = None,
    ) -> RetrievedContext:
        """图搜图：图片字节 → 图片向量 → 图向量路召回。
        用法：ctx = service.search_image(png_bytes, top_k=3)；不支持时返回空 + degraded=True

        三处能力检查，任一不满足就降级返回空结果（不抛异常）：
        embedding 不支持图片 / 向量库没有图向量路 / 调用失败。
        """
        k = top_k or self.top_k
        started = time.perf_counter()
        from ragkit.embeddings import ImageEmbeddings
        from ragkit.retrieval.protocol import ImageVectorStore

        # 先判能力、再干活：不支持图片的模型直接返回空结果，不让异常冒到用户面前
        if not isinstance(self.embeddings, ImageEmbeddings):
            log.warning("当前 embedding 不支持图片输入，图搜图不可用")
            return RetrievedContext(query="<image>", elapsed_ms=0.0, strategy="image",
                                    degraded=True)
        if not isinstance(self.store, ImageVectorStore):
            log.warning("当前向量库不支持图片向量，图搜图不可用")
            return RetrievedContext(query="<image>", elapsed_ms=0.0, strategy="image",
                                    degraded=True)
        try:
            vec = self.embeddings.embed_image(image_bytes)
            hits = self.store.search_by_image(vec, top_k=k, filters=filters)
        # 图搜图是增强功能：任何异常都降级成"没有结果"，不能让它把整个问答请求带崩
        except Exception as exc:  # noqa: BLE001
            log.warning("图搜图失败: %s", exc)
            return RetrievedContext(query="<image>", elapsed_ms=0.0, strategy="image",
                                    degraded=True)
        return RetrievedContext(
            query="<image>", hits=hits,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
            strategy="image",
        )
