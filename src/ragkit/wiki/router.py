"""
Wiki 路由：先问已编译的知识，命中就直答，不命中再走检索。

五道质量门（缺一不可）：
    1. score >= threshold      —— 相似度不够就不能算命中
    2. content_coverage >= 阈值 —— **页面必须覆盖查询的关键内容词**。
       这一道是实测加出来的：只按标题/别名打分时，"Milvus 是什么"这一页会把
       "Milvus 支持哪些索引类型"也判成命中（别名里含 Milvus），命中率虚高到 91.7%，
       但命中页的关键词覆盖率只有 32.6% —— 命中率高 + 内容不对 = 比不命中更糟。
    3. confidence != low       —— 低置信页面可能是未校订草稿，直答等于把幻觉写进知识层
    4. contested != true       —— 有未解冲突时宁可多查一次检索，也不拿争议结论当定论
    5. 不是（volatile 且过期） —— 版本/价格/上限类知识会腐化

评分函数有一个必须避开的数学缺陷：
    纯 bigram Jaccard 对**短标题**天生不利。查询"水位线是什么"（5 个 bigram）
    对标题"水位线"（2 个）只有 2/5 = 0.4，明明命中却过不了 0.6 的阈值。
    所以先做包含判断（标题⊆查询 或 查询⊆标题 → 1.0），再退回 bigram。
    少了这一步，调参时只能用"降阈值"去掩盖评分 bug，顺带放进一堆无关页。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

from ragkit.wiki.schema import WikiPage


@dataclass
class WikiDecision:
    """路由结果（含拒绝原因，便于排查"为什么没命中"）。"""

    hit: bool
    slug: str | None = None
    title: str | None = None
    score: float = 0.0
    reason: str = ""
    gate: str = ""                      # 被哪道门拦下（score / content / confidence / contested / stale）
    coverage: float = 0.0               # 查询内容词在页面中的覆盖率
    page: WikiPage | None = None

    def to_dict(self) -> dict[str, object]:
        """转成可打印/可日志的判断结果。"""
        return {
            "hit": self.hit, "slug": self.slug, "title": self.title,
            "score": round(self.score, 4), "coverage": round(self.coverage, 4),
            "reason": self.reason, "gate": self.gate,
        }


def _bigrams(text: str) -> set:
    text = (text or "").lower().strip()
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _jaccard(a: str, b: str) -> float:
    ga, gb = _bigrams(a), _bigrams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


_STOP_CHARS = set("的是了么呢吗我你他它这那有什么如和对与及在为就都也很要会能可以到把被从向")
_EN_STOP = {"the", "and", "for", "with", "what", "how", "why", "does", "can", "are", "was"}


def content_terms(text: str) -> set[str]:
    """查询的"内容词"：英文/数字词（去停用词）+ 非虚词构成的中文双字。

    为什么不用整句比：自然语言里一半是虚词，拿它们算覆盖率只会稀释信号。
    """
    q = (text or "").lower()
    terms = {t for t in re.findall(r"[a-z0-9]{3,}", q) if t not in _EN_STOP}
    terms |= {
        q[i:i + 2]
        for i in range(len(q) - 1)
        if all("\u4e00" <= c <= "\u9fff" for c in q[i:i + 2])
        and not (q[i] in _STOP_CHARS or q[i + 1] in _STOP_CHARS)
    }
    return terms


def content_coverage(page: WikiPage, query: str) -> float:
    """查询内容词在页面里的覆盖率（标题 + 别名 + 正文一起算）。"""
    terms = content_terms(query)
    if not terms:
        return 0.0
    haystack = " ".join([page.title, *page.aliases, page.body]).lower()
    return round(sum(1 for t in terms if t in haystack) / len(terms), 4)


def score_page(page: WikiPage, query: str) -> float:
    """页面与查询的相关度（0~1）。顺序很重要：包含优先，bigram 兜底。"""
    q = (query or "").lower().strip()
    title = (page.title or "").lower().strip()
    if not q or not title:
        return 0.0

    # ① 包含判断（解决短标题被稀释的数学缺陷）
    # 包含关系直接判满分：短标题的 bigram 数量天生少（「水位线」只有 2 个），
    # 用 Jaccard 算出来只有 0.4，永远过不了 0.6——不先修这个数学缺陷，就只能靠调低阈值掩盖
    if title in q or q in title:
        return 1.0

    best = _jaccard(q, title)

    # ② 别名（"Milvus 是什么" → "Milvus"）
    for alias in page.aliases:
        a = alias.lower().strip()
        if not a:
            continue
        if a in q or q in a:
            # 别名命中给 0.95 不给 1.0：给「标题完全一致」留出余量，两者同时存在时排序才稳定
            best = max(best, 0.95)
        else:
            best = max(best, _jaccard(q, a) * 0.95)

    # ③ 正文关键词覆盖（弱信号，最多补到 0.7）
    tokens = {t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", q)}
    if tokens:
        body = page.body.lower()
        coverage = sum(1 for t in tokens if t in body) / len(tokens)
        # 正文覆盖最多补到 0.7：这是弱信号，长页面靠「词全都有」不该被单独推过阈值
        best = max(best, min(0.7, coverage * 0.9))
    return round(best, 4)


class WikiRouter:
    """把"该不该用 wiki 直答"变成一次可解释的判断。"""

    def __init__(
        self,
        pages: Sequence[WikiPage],
        *,
        threshold: float = 0.6,
        stale_days: int = 90,
        today: str | None = None,
        min_coverage: float = 0.2,     # 阈值扫描的性价比点，见 docs/10
    ) -> None:
        self.pages = list(pages)
        self.threshold = threshold
        self.stale_days = stale_days
        # today 可注入：测过期判定不能依赖真实时钟，否则测试过几个月自己就红了
        self.today = today or date.today().isoformat()
        self.min_coverage = min_coverage

    # ---------------- 查询 ----------------

    def candidates(self, query: str) -> list[tuple[float, WikiPage]]:
        """按相关度排序的候选页（score=0 的不进候选）。"""
        scored = [(score_page(p, query), p) for p in self.pages]
        # 0 分的页面不参与候选：不筛的话「最相关的 0 分页」也会进候选，
        # 日志里就看不出这次其实是完全没命中
        scored = [item for item in scored if item[0] > 0]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    def decide(self, query: str) -> WikiDecision:
        """四道门依次判定，任一不过就降级到 RAG。

        用法：d = router.decide("Milvus 是什么")
              d.hit / d.gate（被哪道门拦下）/ d.reason（人话原因）
        """
        if not (query or "").strip():
            return WikiDecision(False, reason="空查询")
        if not self.pages:
            # 空 wiki 直接把「去跑哪个脚本」写进原因：这是部署时最常见的状况，报错里给解法
            return WikiDecision(False, reason="wiki 为空（先跑 scripts/build_wiki.py）")

        scored = self.candidates(query)
        if not scored:
            return WikiDecision(False, reason="没有可比对的页面")

        score, page = scored[0]
        coverage = content_coverage(page, query)
        # 先把「被哪道门拦下」算出来并带出去：线上只能看到 hit=False 时，
        # 根本分不清是阈值太高、覆盖不足，还是页面过期
        gate = self._gate(page, score, coverage)
        # 未命中也要带上 gate：统计要按门分组，才知道下一步该调阈值还是该补页面
        if gate:
            return WikiDecision(False, slug=page.slug, title=page.title, score=score,
                                gate=gate, reason=self._reason(gate, score, coverage),
                                coverage=coverage)

        return WikiDecision(True, slug=page.slug, title=page.title, score=score,
                            reason="命中已编译知识页", page=page, coverage=coverage)

    # ---------------- 质量门 ----------------

    def _gate(self, page: WikiPage, score: float, coverage: float = 1.0) -> str:
        """按顺序返回被拦下的门名；空串表示全部通过。"""
        if score < self.threshold:
            return "score"
        if coverage < self.min_coverage:
            return "content"
        if page.confidence == "low":
            return "confidence"
        if page.contested:
            return "contested"
        if page.is_stale(self.today, self.stale_days):
            return "stale"
        return ""

    def _reason(self, gate: str, score: float, coverage: float) -> str:
        return {
            "score": f"相似度 {score:.2f} 低于阈值 {self.threshold}",
            "content": f"内容词覆盖率 {coverage:.2f} 低于阈值 {self.min_coverage}（页面答不了这个问题）",
            "confidence": "页面置信度 low（未校订），退回检索",
            "contested": "页面存在未解冲突，退回检索",
            "stale": f"易腐化页面超过 {self.stale_days} 天未更新，退回检索",
        }.get(gate, "未命中")

    # ---------------- 直答组装 ----------------

    @staticmethod
    def compose_answer(page: WikiPage) -> str:
        """直答**只做组装**，不再调模型。

        为什么不再生成一遍：页面已经是校订过的结论，重新生成只会引入幻觉、
        还白付一次生成费。要模型润色的话，那是"写作"需求，不是"问答"需求。
        """
        parts = [page.body.strip()]
        if page.sources:
            parts.append("\n\n---\n\n**出处**：" + "；".join(page.sources[:5]))
        return "\n".join(parts)


@dataclass
class WikiHitStats:
    """批量评估命中率用的小容器（不落盘，只算）。"""

    total: int = 0
    hits: int = 0
    gates: dict[str, int] = field(default_factory=dict)

    @property
    def hit_rate(self) -> float:
        """批量评估时的命中率。"""
        return round(self.hits / self.total, 4) if self.total else 0.0
