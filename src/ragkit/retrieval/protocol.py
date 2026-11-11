"""
检索抽象与内存实现。

为什么要先定义协议再写实现：
    上层（服务/图/评测）只依赖 `VectorStore`，换 Milvus / pgvector / 内存
    都不用改业务逻辑；同时让**离线环境也能跑通整条链路**（CI 里没有 Milvus）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ragkit.ingest.chunker import Chunk


@dataclass
class SearchHit:
    """一条检索结果。刻意保留两路分数，便于排查"为什么它排在前面"。"""

    chunk_id: str
    text: str
    score: float
    metadata: dict[str, object] = field(default_factory=dict)
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rank_fusion: str = "rrf"

    @property
    def source(self) -> str:
        """来源文件名（引用标记用）。"""
        return str(self.metadata.get("filename") or self.metadata.get("source") or "")

    @property
    def title(self) -> str:
        """标题路径（引用标记用）。"""
        return str(self.metadata.get("title") or "")

    @property
    def modality(self) -> str:
        """'text' | 'image'，缺失按 text 兜底（旧数据/旧 store 兼容）。"""
        return str(self.metadata.get("modality") or "text")

    @property
    def image_path(self) -> str:
        """图片块对应的图片相对路径；文本块为 ''。"""
        return str(self.metadata.get("image_path") or "")

    @property
    def page(self) -> int:
        """页码（1 起）；0 表示没有页码。"""
        return int(self.metadata.get("page") or 0)

    def citation(self) -> str:
        """给模型用的引用标记（同源去重时才不会全篇重复引用）。"""
        return f"[{self.source}{(' · ' + self.title) if self.title else ''}]"


@runtime_checkable
class VectorStore(Protocol):
    """向量库最小接口。"""

    def ensure_collection(self, dim: int, *, recreate: bool = False) -> None: ...

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        image_vectors: Sequence[Sequence[float]] | None = None,
    ) -> int: ...

    def search(
        self,
        query_text: str,
        query_vector: Sequence[float],
        top_k: int = 5,
        *,
        filters: dict[str, object] | None = None,
        rrf_k: int = 60,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
    ) -> list[SearchHit]: ...

    def delete_by_source(self, source: str) -> int: ...

    def count(self) -> int: ...

    def drop(self) -> None: ...


@runtime_checkable
class ImageVectorStore(Protocol):
    """支持图片向量的向量库（图搜图）。不具备此能力的 store 直接跳过这一路。"""

    def search_by_image(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        *,
        filters: dict[str, object] | None = None,
    ) -> list[SearchHit]: ...


# ============================================================
# 内存实现：离线可用、确定性、零依赖
# ============================================================


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        # 空向量直接给 0 分：文本块的图向量是零向量，硬算会得到 nan，
        # 而 nan 参与排序会把整个候选列表的顺序搞乱
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    # 余弦 = 点积 / (模长×模长)；任一向量为零时返回 0，避免除零
    return dot / (na * nb) if na and nb else 0.0


def _bm25_like(query: str, text: str, k1: float = 1.2, b: float = 0.75) -> float:
    """极简 BM25 近似（无语料统计，仅供离线打通链路）。

    说明：真实的 BM25 需要全语料的 IDF 与文档长度分布，
    生产环境应直接用 Milvus 内置的 BM25（见 milvus_store.py）。
    这里只做"词命中打分"，用于在没有 Milvus 时验证融合逻辑。
    """
    import re

    q_terms = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
    # 中文按字匹配（离线近似，不做分词）
    # 离线按单字匹配：没有分词器，单字至少不漏；代价是「中国」会命中所有含「中」或「国」的文本
    q_terms |= {ch for ch in (query or "") if "\u4e00" <= ch <= "\u9fff"}
    if not q_terms:
        return 0.0
    lowered = (text or "").lower()
    tf = sum(lowered.count(t) for t in q_terms)
    if tf == 0:
        return 0.0
    # 800 是拍的平均文档长度（正好等于默认 chunk_size）：离线没有语料统计只能这样近似，
    # 所以这个分数只配用来比排序，不能当绝对质量指标
    length_norm = 1 - b + b * (len(lowered) / 800)
    return (tf * (k1 + 1)) / (tf + k1 * length_norm)


class InMemoryStore:
    """内存向量库：稠密余弦 + 词面 BM25 近似 + RRF 融合。

    定位：测试、演示、CI。**不要**用它评估真实检索质量。
    """

    def __init__(self) -> None:
        # 用 dict 而不是 list：chunk_id 天然是主键，upsert 覆盖、去重、按 id 取正文都不用额外索引
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, list[float]] = {}
        self._img_vectors: dict[str, list[float]] = {}
        self._dim: int | None = None

    def ensure_collection(self, dim: int, *, recreate: bool = False) -> None:
        """确保集合存在；recreate=True 时先删后建。"""
        if recreate:
            self.drop()
        self._dim = dim

    def upsert(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        image_vectors: Sequence[Sequence[float]] | None = None,
    ) -> int:
        """写入块与向量；chunk_id 相同即覆盖（幂等入库的基础）。"""
        if len(chunks) != len(vectors):
            # 长度不一致必须当场炸：错位写入会让向量和正文永久错配，而且事后完全查不出来
            raise ValueError("chunks 与 vectors 数量必须一致")
        if image_vectors is not None and len(image_vectors) != len(chunks):
            raise ValueError("image_vectors 与 chunks 数量必须一致")
        for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
            self._chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = list(vec)
            # 只给带 image_path 的块存图向量：文本块没有图，存进去只是零向量白占内存
            if image_vectors is not None and chunk.metadata.get("image_path"):
                self._img_vectors[chunk.chunk_id] = list(image_vectors[i])
        return len(chunks)

    def count(self) -> int:
        """库内块数量。"""
        return len(self._chunks)

    def delete_by_source(self, source: str) -> int:
        """按来源删除块（增量同步：文档修改/删除时先清旧块）。"""
        stale = [
            cid for cid, c in self._chunks.items() if c.metadata.get("source") == source
        ]
        for cid in stale:
            self._chunks.pop(cid, None)
            self._vectors.pop(cid, None)
            self._img_vectors.pop(cid, None)
        return len(stale)

    def drop(self) -> None:
        """清空数据。"""
        self._chunks.clear()
        self._vectors.clear()
        self._img_vectors.clear()

    # ---- 图片向量（图搜图）----

    def search_by_image(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        *,
        filters: dict[str, object] | None = None,
    ) -> list[SearchHit]:
        """单路（图向量余弦）召回：只对带图向量的块打分。"""
        ranked: list[tuple[str, float]] = []
        for cid, vec in self._img_vectors.items():
            chunk = self._chunks.get(cid)
            if chunk is None or not self._match_filters(chunk.metadata, filters):
                continue
            ranked.append((cid, _cosine(query_vector, vec)))
        # 图片只有一路，不接 RRF：没有第二路可融合，余弦分数就是最终排名依据
        ranked.sort(key=lambda x: x[1], reverse=True)
        return [
            SearchHit(
                chunk_id=cid,
                text=self._chunks[cid].text,
                score=score,
                metadata=dict(self._chunks[cid].metadata),
                dense_score=score,
                sparse_score=0.0,
                rank_fusion="image",
            )
            for cid, score in ranked[:top_k]
        ]

    @staticmethod
    def _match_filters(metadata: dict[str, object], filters: dict[str, object] | None) -> bool:
        if not filters:
            return True
        for key, value in filters.items():
            # 列表值 = 集合过滤（acl 权限组）：元数据与请求组有交集才放行。
            # 与 Milvus 的 json_contains_any 语义对齐，两套实现行为不分叉
            if isinstance(value, (list, tuple, set)):
                meta_val = metadata.get(key)
                meta_items = (
                    meta_val if isinstance(meta_val, (list, tuple, set))
                    else {str(meta_val)} if meta_val is not None else set()
                )
                if not (set(meta_items) & set(value)):
                    return False
                continue
            # 只做等值匹配（Milvus 表达式在这里也只支持等值）：
            # 别在这儿偷偷加范围/模糊匹配，否则两套实现的行为会分叉
            if metadata.get(key) != value:
                return False
        return True

    def search(
        self,
        query_text: str,
        query_vector: Sequence[float],
        top_k: int = 5,
        *,
        filters: dict[str, object] | None = None,
        rrf_k: int = 60,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
    ) -> list[SearchHit]:
        """单查询检索：文本两路融合 + 可选图片向量。"""
        dense_ranked: list[tuple[str, float]] = []
        sparse_ranked: list[tuple[str, float]] = []

        for cid, chunk in self._chunks.items():
            if not self._match_filters(chunk.metadata, filters):
                continue
            dense_ranked.append((cid, _cosine(query_vector, self._vectors[cid])))
            sparse_ranked.append((cid, _bm25_like(query_text, chunk.text)))

        dense_ranked.sort(key=lambda x: x[1], reverse=True)
        sparse_ranked.sort(key=lambda x: x[1], reverse=True)

        return _rrf_fuse(
            self._chunks, dense_ranked, sparse_ranked, top_k=top_k, rrf_k=rrf_k
        )


def _rrf_fuse(
    chunks: dict[str, Chunk],
    dense_ranked: list[tuple[str, float]],
    sparse_ranked: list[tuple[str, float]],
    *,
    top_k: int,
    rrf_k: int = 60,
) -> list[SearchHit]:
    """互易等级融合（RRF）：按"排名"而不是"分数"合并两路结果。

    为什么用 RRF 而不是加权求和：
        稠密相似度（0~1）与 BM25 分数（0~几十）量纲完全不同，
        加权求和前必须归一化，而归一化参数很脆；
        RRF 只看排名，天然免疫量纲问题，且不需要调权重。
        代价：丢失了"第一名比第二名强多少"的信息。
    """
    dense_scores = dict(dense_ranked)
    sparse_scores = dict(sparse_ranked)
    fused: dict[str, float] = {}

    # 名次从 1 开始：每个来源贡献 1/(k+rank)，两路都命中就叠加
    for rank, (cid, _score) in enumerate(dense_ranked, start=1):
        # 两路都命中的块会把两份分数相加——这正是 RRF 的价值：
        # 同时被语义和关键词命中的，排名会明显上浮
        fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    for rank, (cid, _score) in enumerate(sparse_ranked, start=1):
        fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    ordered = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        SearchHit(
            chunk_id=cid,
            text=chunks[cid].text,
            score=score,
            metadata=dict(chunks[cid].metadata),
            dense_score=dense_scores.get(cid, 0.0),
            sparse_score=sparse_scores.get(cid, 0.0),
            # 记录融合方式：报告里要能分清「这条分数是 RRF 出来的」还是「重排之后的」，否则调参时数字对不上
            rank_fusion="rrf",
        )
        for cid, score in ordered
    ]
