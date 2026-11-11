"""
重排（Rerank）：可选的第二阶段排序。

为什么需要它：向量召回追求"召回率"，会把一大批候选捞回来；
重排模型（cross-encoder）把问题和候选**拼在一起**过一遍模型，
精度远高于双塔向量，但慢得多。所以正确姿势是：
先向量/关键词多召回（快、全），再重排少量候选（慢、准）。

降级策略（工程要点）：
    重排服务挂了/没配，检索必须能继续用 —— 直接退回融合分排序，
    只打一条 WARNING。绝不能因为"精排不可用"就让整个问答不可用。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from ragkit.retrieval.protocol import SearchHit

logger = logging.getLogger("ragkit.retrieval.rerank")


@runtime_checkable
class Reranker(Protocol):
    """重排接口：输入候选与目标条数，输出重新排序后的列表。"""
    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[SearchHit]: ...


class NoopReranker:
    """不做重排（默认）。保留原顺序，只截断。"""

    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[SearchHit]:
        """对候选重新排序并截断到 top_n。"""
        return list(hits)[:top_n]


class KeywordOverlapReranker:
    """轻量重排：按问题与候选的词面重合度微调（零依赖，可离线跑）。

    为什么还要写它：在没有重排模型时，RRF 融合只认排名不认分数，
    偶尔会出现"明显更相关的文档排在后面"。这个词面重合打分很小（±0.15），
    只用来打破平局，不改变整体排序逻辑。
    """

    def __init__(self, weight: float = 0.15) -> None:
        self.weight = weight

    @staticmethod
    def _terms(text: str) -> set:
        import re

        terms = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
        terms |= {
            text[i : i + 2]
            for i in range(len(text or "") - 1)
            if all("\u4e00" <= ch <= "\u9fff" for ch in text[i : i + 2])
        }
        return {t for t in terms if t.strip()}

    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[SearchHit]:
        """对候选重新排序并截断到 top_n。"""
        q_terms = self._terms(query)
        scored = []
        for hit in hits:
            overlap = len(q_terms & self._terms(hit.text)) / (len(q_terms) or 1)
            # 只在原分上叠一个很小的加项：重排是「微调」，若把词面重合当主分，
            # 长文档会靠堆词胜出，反而比 RRF 更差
            scored.append((hit.score + self.weight * overlap, hit))
        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for score, hit in scored[:top_n]:
            # 写进 metadata 而不覆盖 hit.score：出问题时要能对比「重排前 / 重排后」两个分数
            hit.metadata["rerank_score"] = round(score, 4)
            out.append(hit)
        return out


class ApiReranker:
    """调用外部重排服务（OpenAI 兼容的 /rerank 或自定义 HTTP 接口）。

    这里只留接口与降级骨架：真实项目接 BGE-Reranker / Cohere Rerank /
    自建 TEI 服务时，把 HTTP 调用填进 `_call` 即可，其余逻辑不动。
    """

    # 5 秒是硬上限：重排在检索链路里，它慢就等于整个问答慢，宁可降级
    def __init__(self, endpoint: str, model: str = "bge-reranker-v2-m3", timeout: float = 5.0) -> None:
        self.endpoint = endpoint
        self.model = model
        self.timeout = timeout

    def _call(self, query: str, texts: list[str]) -> list[float] | None:
        import httpx

        try:
            resp = httpx.post(
                self.endpoint,
                json={"model": self.model, "query": query, "documents": texts},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            # 兼容常见返回格式：{"results":[{"relevance_score":..}]} 或 {"scores":[...]}
            if "results" in data:
                return [float(r.get("relevance_score", 0.0)) for r in data["results"]]
            return [float(s) for s in data.get("scores", [])]
        except Exception as exc:  # noqa: BLE001
            logger.warning("重排服务调用失败，退回融合排序: %s", exc)
            return None

    def rerank(self, query: str, hits: Sequence[SearchHit], top_n: int) -> list[SearchHit]:
        """对候选重新排序并截断到 top_n。"""
        hits = list(hits)
        scores = self._call(query, [h.text for h in hits])
        # 数量对不上也必须降级：错位的排序比不排序更糟（等于把 A 的分贴到 B 上）
        if scores is None or len(scores) != len(hits):
            return hits[:top_n]          # 降级：原样返回
        for hit, s in zip(hits, scores):
            hit.metadata["rerank_score"] = round(float(s), 4)
        # 取不到重排分就退回原分：每条都有排序依据，不会因为缺字段抛 KeyError
        ordered = sorted(hits, key=lambda h: h.metadata.get("rerank_score", h.score), reverse=True)
        return ordered[:top_n]


def build_reranker():
    """按配置构造重排器；未启用或异常时返回 Noop（保证链路不断）。"""
    from ragkit.config import get_settings

    s = get_settings().retrieval
    if not s.enable_rerank:
        return NoopReranker()
    # 配了外部重排服务就用 ApiReranker：精度高但依赖网络
    if s.rerank_endpoint:
        return ApiReranker(endpoint=s.rerank_endpoint, model=s.rerank_model)
    # 未配置外部服务时用轻量重排，保证行为确定
    # 没配外部服务也用轻量重排：行为确定可解释，
    # 比「开关打开了但其实什么都没做」诚实
    return KeywordOverlapReranker()