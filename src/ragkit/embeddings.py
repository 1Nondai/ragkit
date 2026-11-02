"""
Embedding 抽象与两种实现。

为什么要抽象：
    生产用真实模型（OpenAI 兼容接口 / 本地 BGE），测试和 CI 需要一个
    **零依赖、确定性**的实现。把 embedding 变成可替换的组件，离线也能把
    "入库 → 检索 → 评测"整条链路跑通，评测结果不掺入网络抖动。

两种实现的定位（面试要能说清）：
  - OpenAICompatEmbedding：语义质量好，但依赖网络与计费；
  - HashingEmbedding：词袋哈希，**没有语义能力**，只保证"同样的输入得到同样的向量"。
    它存在的唯一目的是让单元测试和演示不依赖外部服务——
    绝不能拿它评估检索质量（用它算 recall 是自欺欺人）。
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable


@runtime_checkable
class Embeddings(Protocol):
    """最小接口：够用即可，不绑定任何具体 SDK。"""

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


# ============================================================
# 离线确定性实现：词袋哈希
# ============================================================


class HashingEmbedding:
    """把文本哈希成固定维度的稀疏-稠密混合向量（确定性、零依赖）。

    原理（很简单，但够用）：
        1. 英文按单词切、中文按单字与双字切（双字能保留一点词序信息）；
        2. 每个 token 哈希到 dim 维中的一个位置，按出现的符号累加；
        3. L2 归一化，使内积等价于余弦相似度。

    为什么不能用于质量评估：它没有语义泛化能力，"芯片"和"半导体"
    在它的向量空间里毫无关系。用它跑出来的 recall 只说明"管道通不通"。
    """

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim 必须为正整数")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        lowered = (text or "").lower()
        tokens: list[str] = []
        # 英文/数字：按非字母数字切
        for tok in re.findall(r"[a-z0-9]+", lowered):
            tokens.append(tok)
        # 中文：单字 + 相邻双字（双字保留部分词序）
        for run in re.findall(r"[\u4e00-\u9fff]+", lowered):
            tokens.extend(run)
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        return tokens

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = self._tokenize(text)
        if not tokens:
            return vec
        for tok in tokens:
            # 用 blake2b 取前 8 字节做索引，比内置 hash() 更稳定（不受 PYTHONHASHSEED 影响）
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "big") % self._dim
            sign = 1.0 if digest[-1] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


# ============================================================
# 在线实现：OpenAI 兼容接口
# ============================================================


class OpenAICompatEmbedding:
    """通过 OpenAI 兼容接口取稠密向量（DeepSeek/通义/智谱/OpenAI 均可用）。

    惰性导入：构造时不 import SDK，避免"只想算个哈希"也被迫装依赖。
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        dim: int = 1024,
        batch_size: int = 32,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self._dim = dim
        self.batch_size = batch_size
        self._client = None

    @property
    def dim(self) -> int:
        return self._dim

    def _ensure_client(self):
        if self._client is None:
            from langchain_openai import OpenAIEmbeddings  # 惰性导入

            kwargs = {"model": self.model}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            if self.api_key:
                kwargs["api_key"] = self.api_key
            self._client = OpenAIEmbeddings(**kwargs)
        return self._client

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        client = self._ensure_client()
        out: list[list[float]] = []
        texts = list(texts)
        for i in range(0, len(texts), self.batch_size):
            out.extend(client.embed_documents(texts[i : i + self.batch_size]))
        if out and len(out[0]) != self._dim:
            self._dim = len(out[0])
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._ensure_client().embed_query(text)


def build_embeddings():
    """按配置构造 embedding（工厂方法，避免调用方关心具体类）。"""
    from ragkit.config import get_settings

    s = get_settings().embedding
    if s.provider == "hashing":
        return HashingEmbedding(dim=256)
    if s.provider == "openai":
        from ragkit.config import get_settings as _gs

        dim = _gs().milvus.dense_dim
        return OpenAICompatEmbedding(
            model=s.model, base_url=s.base_url, api_key=s.api_key,
            dim=dim, batch_size=s.batch_size,
        )
    raise ValueError(f"未知的 embedding provider: {s.provider}")
