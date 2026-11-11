"""

from __future__ import annotations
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



import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable


@runtime_checkable
# Protocol = 结构化类型：不用继承，方法齐了就算实现；
# @runtime_checkable 让它可以被 isinstance 判断（不加会 RuntimeError）
class Embeddings(Protocol):
    """最小接口：够用即可，不绑定任何具体 SDK。"""

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable #允许在运行时isinstance检查是否实现了Embeddings协议的类
class ImageEmbeddings(Protocol):
    """支持图片输入的 embedding（图搜图/图搜文用）。

    单独定义协议而不是塞进 Embeddings：绝大多数文本 embedding 模型
    不支持图片输入，用 isinstance 判能力、不支持就跳过图片这一路。
    """

    def embed_image(self, image_bytes: bytes) -> list[float]: ...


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
            # 早失败：dim=0 要到建 Milvus 集合时才炸，报错信息完全指不回这里
            raise ValueError("dim 必须为正整数")
        self._dim = dim

    @property
    def dim(self) -> int:
        """向量维度（建集合时必须与模型一致）。"""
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
            # 中文单字全切：保证"只查一个汉字"（比如"池"）也能命中
            tokens.extend(run)
            # 再补相邻双字：单字丢词序，双字能区分"中国银行"和"银行中国"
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
            # 符号哈希（signed hashing）：同一个 token 固定落在正端或负端。
            # 如果一律 +1，不同 token 撞到同一维就会互相叠加放大，造成热门维度虚高
            sign = 1.0 if digest[-1] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            # L2 归一化后内积即余弦相似度，Milvus 用 IP 度量就能直接比
            vec = [v / norm for v in vec]
        return vec
#Sequence[str] 一个字符串序列，比如 list[str] 或 tuple[str]更加灵活
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """批量编码文档（入库用）。"""
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """编码单条查询（检索用；与入库必须是同一个模型）。"""
        return self._embed_one(text)

    def embed_image(self, image_bytes: bytes) -> list[float]:
        """图片字节 → 确定性向量（哈希填充，**没有语义能力**）。

        同样的图得到同样的向量，所以离线能验证"图搜图"的管道；
        但两张语义相似、像素不同的图在它眼里毫不相关。
        """
        vec = [0.0] * self._dim
        data = image_bytes or b""
        for i in range(self._dim):
            # 每一维用"图片字节 + 维度序号"分别哈希：同一张图永远得到同一向量，不同图几乎必然不同
            digest = hashlib.blake2b(data + i.to_bytes(4, "big"), digest_size=8).digest()
            vec[i] = 1.0 if digest[-1] % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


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
        """向量维度（建集合时必须与模型一致）。"""
        return self._dim

    def _ensure_client(self):
        if self._client is None:
            # 放在方法里而不是模块顶部：没装 langchain 的人也能 import 本模块、用哈希实现跑测试
            from langchain_openai import OpenAIEmbeddings  # 惰性导入

            kwargs = {"model": self.model}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            if self.api_key:
                kwargs["api_key"] = self.api_key
            self._client = OpenAIEmbeddings(**kwargs)
        return self._client

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """批量编码文档（入库用）。"""
        client = self._ensure_client()
        out: list[list[float]] = []
        texts = list(texts)
        for i in range(0, len(texts), self.batch_size):
            # 按 batch_size 分批：一次塞太多条会被服务端限流或截断，而且失败要重试整批
            out.extend(client.embed_documents(texts[i : i + self.batch_size]))
        # 用第一次返回的真实维度纠正配置：各家"声明的维度"经常和实际不一致，
        # 不纠正的话建集合用的维度和写入的向量对不上，Milvus 直接报 schema 错
        if out and len(out[0]) != self._dim:
            self._dim = len(out[0])
        return out

    def embed_query(self, text: str) -> list[float]:
        """编码单条查询（检索用；与入库必须是同一个模型）。"""
        return self._ensure_client().embed_query(text)


class DashScopeMultimodalEmbedding:
    """阿里云多模态 embedding（multimodal-embedding-v1，图文对齐 1024 维）。

    调用方式照官方文档（input 为 [{"image": ...}, {"text": ...}] 的列表），
    但**本机没有阿里云 key，未对真实服务验证过**；离线测试只覆盖
    "构造不炸 / 不支持时降级"这两层。接入真实 key 后第一件事：
    用 20 张图跑一遍 Recall@5 确认调用形状与文档一致。
    """

    def __init__(self, model: str = "multimodal-embedding-v1", *,
                 api_key: str | None = None, dim: int = 1024) -> None:
        self.model = model
        self.api_key = api_key
        self._dim = dim

    @property
    def dim(self) -> int:
        """向量维度（建集合时必须与模型一致）。"""
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """批量编码文档（入库用）。"""
        # 官方接口一次只返回一条 embedding，只能逐条调；批量入库时这里就是主要耗时点
        return [self._call([{"text": t}]) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """编码单条查询（检索用；与入库必须是同一个模型）。"""
        return self._call([{"text": text}])

    def embed_image(self, image_bytes: bytes) -> list[float]:
        """图片字节 → 向量（图搜图用；仅多模态模型支持）。"""
        import base64
        b64 = base64.b64encode(image_bytes).decode("ascii")
        return self._call([{"image": b64}])

    def _call(self, input_data: list[dict]) -> list[float]:
        try:
            from dashscope import TextEmbedding
        except ImportError as exc:
            raise RuntimeError("需要安装 dashscope：pip install dashscope") from exc
        kwargs = {"model": self.model, "input": input_data}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        resp = TextEmbedding.call(**kwargs)
        # dashscope 不抛异常，而是把错误放进 status_code / code / message：
        # 不自己查就会把错误响应当成向量写进库
        if resp.status_code != 200:
            raise RuntimeError(f"multimodal embedding 失败: {resp.code} {resp.message}")
        # 只取 [0]：一次只传了一条 input。这里绝不能混传图文两条——取错下标会拿到另一个模态的向量
        vec = resp.output["embeddings"][0]["embedding"]
        return [float(v) for v in vec]


def build_embeddings():
    """按配置构造 embedding（工厂方法，避免调用方关心具体类）。"""
    from ragkit.config import get_settings

    s = get_settings().embedding
    if s.provider == "hashing":
        # 固定 256 维：哈希向量的维度和语义质量无关，256 足够区分，再大只是白占内存
        return HashingEmbedding(dim=256)
    if s.provider == "openai":
        from ragkit.config import get_settings as _gs

        # 用集合维度而不是模型默认值：建集合按这个维度，两边不一致写入就会报 schema 错误
        dim = _gs().milvus.dense_dim
        return OpenAICompatEmbedding(
            model=s.model, base_url=s.base_url, api_key=s.api_key,
            dim=dim, batch_size=s.batch_size,
        )
    if s.provider == "dashscope-mm":
        return DashScopeMultimodalEmbedding(model=s.model, api_key=s.api_key,
                                            dim=s.dim_override or 1024)
    raise ValueError(f"未知的 embedding provider: {s.provider}")
