"""
全局配置（pydantic-settings）。

为什么单独抽一层配置：
    原实现把 Milvus 地址、collection 名、模型地址直接写成模块级常量
    （`MILVUS_URI = 'http://1.95.116.112:19530'`），有三个后果：
      1. 换环境要改源码，改完容易提交上去；
      2. 无法区分开发/测试/生产；
      3. 密钥和地址混在代码里，公开仓库等于泄露。
    这里改成"环境变量 + .env 文件"单一来源，且**导入时不产生副作用**
    （不建连接、不读网络），这样测试和 CI 都能安全地 import。

用法：
    from ragkit.config import settings
    settings.milvus.uri
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根（src 的上一级），用于定位 data/ 与 .env
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class MilvusSettings(BaseSettings):
    """向量库连接与集合配置。"""

    # extra="ignore"：机器上残留的、本项目不认识的 RAG_* 变量直接忽略；
    # 否则同事环境里一条旧配置就能让服务起不来
    model_config = SettingsConfigDict(extra="ignore")

    # Field(默认值, description=...)：pydantic 字段声明；ge/le 是范围校验，超了启动即报错
    uri: str = Field(
        default="http://127.0.0.1:19530",
        description="Milvus 地址；本地 docker compose 默认 19530。Milvus Lite 可填 './rag.db'",
    )
    collection: str = Field(default="rag_enterprise", description="集合名")
    user: str | None = None
    password: str | None = None
    database: str = "default"

    dense_dim: int = Field(default=1024, description="稠密向量维度，必须与所选 embedding 模型一致")
    rrf_k: int = Field(default=60, ge=1, description="RRF 平滑参数：越小越偏向高排名项")
    # 默认 False 是为了"开箱能跑"，代价是地址写错会静默降级到内存库（数据看着正常但其实是空的）；
    # 生产必须显式设成 True
    strict: bool = Field(
        default=False,
        description="True=连不上 Milvus 直接启动失败；生产必须开，否则会悄悄落到内存库",
    )

    # 混合检索权重（走 WeightedRanker 时生效；RRF 时忽略）
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    sparse_weight: float = Field(default=0.4, ge=0.0, le=1.0)

    # Literal 限定取值：写错在启动时就报错，不用等运行到那一步
    # 选 IP 不选 COSINE：向量在 embedding 里已经 L2 归一化，两者等价，而 IP 的索引计算更省
    search_metric: Literal["IP", "COSINE", "L2"] = "IP"
    # Bounded：写完立刻能查到（本项目是单机写、读多），Strong 每次查询都要等同步，白花延迟
    consistency_level: Literal["Strong", "Session", "Bounded", "Eventually"] = "Bounded"
    timeout: float = Field(default=20.0, description="单次搜索超时（秒）")


class EmbeddingSettings(BaseSettings):
    """Embedding 提供方。

    为什么要可插拔：
        生产用 OpenAI 兼容接口，本地/离线用 HashingEmbedding（确定性、零依赖）。
        这样 CI 与单元测试不需要网络和模型权重，也能把检索链路跑通。
    """

    model_config = SettingsConfigDict(extra="ignore")

    # 默认 hashing 而不是 openai：没配 key 的机器必须能启动。
    # 宁可效果差，也不要在 import 阶段因为缺密钥直接崩
    provider: Literal["openai", "hashing", "dashscope-mm"] = Field(
        default="hashing",
        description="openai=OpenAI 兼容文本接口；hashing=离线确定性向量（仅测试/演示）；"
                    "dashscope-mm=阿里云多模态 embedding（图文对齐）",
    )
    model: str = "text-embedding-3-small"
    base_url: str | None = None
    api_key: str | None = None
    batch_size: int = Field(default=32, ge=1) #一次处理的个数
    normalize: bool = True #是否归一化向量，跟模型默认一致
    dim_override: int | None = Field(default=None, description="dashscope-mm 词向量用，默认 1024")


class LlmSettings(BaseSettings):
    """大模型配置（OpenAI 兼容协议，DeepSeek / 智谱 / 通义都走这一套）。"""

    model_config = SettingsConfigDict(extra="ignore")

    base_url: str = "https://api.deepseek.com"
    api_key: str | None = None
    model: str = "deepseek-chat"
    # 0.0 是刻意的：知识库问答要可复现、少幻觉；发散性在这里只有负收益
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1)
    timeout: float = Field(default=60.0)

    # 摘要/判定用小模型更省钱；留空则复用主模型
    # 判定类调用（路由/相关度评分/幻觉校验）输出只有"是/否"，用小模型就够；留空则复用主模型
    judge_model: str | None = None


class OcrSettings(BaseSettings):
    """OCR 提供方。

    为什么要三档：none 只抽 PDF 文本层（零依赖、永不失败）；
    rapidocr 本地 CPU 识别扫描件文字（无版面类别）；
    dots 打 dots.ocr 服务拿完整版面（Title/Table/Formula...，需要 GPU 服务）。
    """

    model_config = SettingsConfigDict(extra="ignore")

    provider: Literal["none", "rapidocr", "dots"] = Field(
        default="none",
        description="none=只抽 PDF 文本层；rapidocr=本地 OCR；dots=dots.ocr 版面解析",
    )
    dots_base_url: str = "http://127.0.0.1:6006/v1"
    dots_model: str = "dots_ocr"
    dots_api_key: str | None = None
    dots_max_tokens: int = Field(default=16384, ge=1)
    timeout: float = Field(default=120.0, description="单页 OCR 超时（秒）")


class CaptionSettings(BaseSettings):
    """图片描述配置。描述是增强不是必需：key 没配时自动退化为不生成。"""

    model_config = SettingsConfigDict(extra="ignore")

    enabled: bool = Field(default=True, description="False=图片块只用 OCR 文字，不发描述请求")
    model: str | None = Field(default=None, description="视觉模型名；None=复用 llm.model")
    base_url: str | None = Field(default=None, description="None=复用 llm.base_url")
    api_key: str | None = Field(default=None, description="None=复用 llm.api_key")
    max_chars: int = Field(default=200, ge=20, le=1000, description="单条描述硬截断长度")
    timeout: float = Field(default=120.0)


class IngestSettings(BaseSettings):
    """数据入库配置。"""

    model_config = SettingsConfigDict(extra="ignore")

    data_dir: Path = Field(default=PROJECT_ROOT / "data" / "raw")
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    min_chunk_chars: int = Field(default=30, description="过短的块直接丢弃，避免噪声")
    batch_size: int = Field(default=64, ge=1)
    enable_semantic_split: bool = Field(
        default=False,
        description="是否启用语义切分（需要 embedding，成本高；默认关闭走结构+递归切分）",
    )
    default_acl: str = Field(
        default="public",
        description="文档未声明 front-matter acl 时的默认权限组（逗号分隔多个）",
    )

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_lt_size(cls, v: int, info) -> int:
        size = info.data.get("chunk_size", 800)
        if v >= size:
            raise ValueError("chunk_overlap 必须小于 chunk_size，否则块之间会完全重复")
        return v


class RetrievalSettings(BaseSettings):
    """检索与重排配置。"""

    model_config = SettingsConfigDict(extra="ignore")

    top_k: int = Field(default=5, ge=1, le=50)
    candidate_multiplier: int = Field(
        default=4, ge=1, le=10, description="先多召回、重排后再截断，提升 top_k 质量"
    )
    score_threshold: float = Field(default=0.0, ge=0.0, le=1.0, description="低于该分数的候选丢弃")
    enable_rerank: bool = Field(default=False, description="是否启用二次重排（需 rerank 服务）")
    rerank_endpoint: str | None = Field(
        default=None, description="外部重排服务地址；配了就用 ApiReranker，没配用轻量词面重排"
    )
    rerank_model: str = Field(default="bge-reranker-v2-m3", description="外部重排模型名")
    rerank_top_n: int = Field(default=5, ge=1)
    filter_category: str | None = Field(
        default=None, description="按 category 过滤；None 表示不过滤"
    )
    max_query_chars: int = Field(default=500, ge=50)


class GraphSettings(BaseSettings):
    """Corrective / Adaptive RAG 的控制参数。

    为什么要有上限：
        自我纠正型 RAG 本质是"检索→评估→改写→再检索"的循环。
        没有上限时，遇到知识库里没有的问题会一直转圈，把延迟和成本打爆。
    """

    model_config = SettingsConfigDict(extra="ignore")

    max_rewrite: int = Field(default=2, ge=0, le=5, description="查询改写次数上限")
    max_generate_retry: int = Field(default=1, ge=0, le=3, description="幻觉/答非所问后的重试上限")
    enable_web_fallback: bool = Field(default=False, description="无可用文档时是否走联网检索")
    enable_route: bool = Field(default=True, description="是否启用数据源路由（知识库 vs 联网）")
    min_grounded_score: float = Field(
        default=0.3, ge=0.0, le=1.0,
        description="判定'检索够用'的最低覆盖率；太低→频繁重试，太高→直接放弃检索",
    )


class WikiSettings(BaseSettings):
    """Wiki 增强层（可选，默认关闭）。

    为什么默认关：
        它是一条**可回滚的增强**，不是主链路。默认关闭意味着"删掉这一个配置块
        就等于没加过"，回滚零成本 —— 先做这一步，再谈它值不值。
    """

    model_config = SettingsConfigDict(extra="ignore")

    enabled: bool = Field(default=False, description="总开关：关闭时完全不影响原链路")
    root: Path = Field(default=PROJECT_ROOT / "wiki", description="wiki 目录")
    hit_threshold: float = Field(default=0.6, ge=0.0, le=1.0, description="路由命中阈值")
    min_coverage: float = Field(
        default=0.2, ge=0.0, le=1.0,
        description="内容词覆盖率门槛：0.2 是本语料实测的性价比点（见 docs/10 的阈值扫描）",
    )
    stale_days: int = Field(default=90, ge=1, description="volatile 页面多少天算过期")
    writeback_enabled: bool = Field(default=False, description="是否把高价值问答沉淀成草稿")
    writeback_score: float = Field(default=0.7, ge=0.0, le=1.0)


class ObsSettings(BaseSettings):
    """Langfuse 观测配置（可选，默认关闭）。

    为什么要可观测：RAG 线上问题大多是"检索没捞到"或"哪一步慢"，
    靠日志猜不如把每次请求的节点轨迹、模型调用、质量分数结构化存下来。
    Langfuse（开源自托管）是这类 LLM 观测平台的事实标准之一。

    为什么默认关：
        与 wiki 层同一原则——观测是旁路不是主链路。没配 key 的机器必须能
        原样启动，langfuse SDK 也不会被加载（可选依赖，删掉这个配置块
        就等于没加过）。CI 故意不装 langfuse，持续验证降级路径。
    """

    model_config = SettingsConfigDict(extra="ignore")

    enabled: bool = Field(default=False, description="总开关：False 时不加载 langfuse SDK")
    public_key: str | None = Field(default=None, description="Langfuse 项目 public key")
    secret_key: str | None = Field(default=None, description="Langfuse 项目 secret key")
    host: str = Field(default="http://127.0.0.1:3000", description="Langfuse 服务地址（自托管默认 3000）")
    environment: str = Field(default="development", description="环境标签（development/staging/production）")
    sample_rate: float = Field(default=1.0, ge=0.0, le=1.0, description="采样率：0.1 = 只上报 10% 请求")
    flush_on_finish: bool = Field(default=True, description="每次请求结束即 flush；批量压测时可关掉攒批")


class ApiSettings(BaseSettings):
    """服务层配置。"""

    model_config = SettingsConfigDict(extra="ignore")

    host: str = "127.0.0.1"
    port: int = Field(default=8099, ge=1, le=65535)
    api_key: str | None = Field(default=None, description="设置后 /chat 需带 X-API-Key")
    cors_origins: str = "*"


class Settings(BaseSettings):
    """聚合配置。env 前缀 RAG_，支持 .env 文件。"""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_prefix="RAG_",
        # 层级分隔用双下划线：字段名本身含单下划线（dense_dim、min_coverage），
        # 用单下划线就分不清「这是层级还是字段名的一部分」（RAG_MILVUS__DENSE_DIM）
        env_nested_delimiter="__", extra="ignore",
    )

    env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    milvus: MilvusSettings = MilvusSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    llm: LlmSettings = LlmSettings()
    ingest: IngestSettings = IngestSettings()
    ocr: OcrSettings = OcrSettings()
    caption: CaptionSettings = CaptionSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    wiki: WikiSettings = WikiSettings()
    graph: GraphSettings = GraphSettings()
    obs: ObsSettings = ObsSettings()
    api: ApiSettings = ApiSettings()


# lru_cache(maxsize=1)：这个函数整个进程只执行一次；测试里 cache_clear() 可强制重读
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程级单例。用 lru_cache 而不是模块级实例，测试里可以 clear_cache 后重载。"""
    return Settings()


# 便捷常量：业务代码 `from ragkit.config import settings`
# 模块级常量方便 `from ragkit.config import settings`；代价是 import 时就固化了，
# 测试里改完环境变量必须调 reload_settings() 才生效
settings = get_settings()


def reload_settings() -> Settings:
    """重新读取配置（测试与热加载用）。"""
    # lru_cache 不清掉，改环境变量毫无作用：pydantic 只在构造对象那一刻读环境
    get_settings.cache_clear()
    return get_settings()


def redacted() -> dict:
    """可安全打印的配置快照（密钥打码）。用于 /health 与日志。"""
    s = get_settings()
    return {
        "env": s.env,
        "log_level": s.log_level,
        "milvus": {"uri": s.milvus.uri, "collection": s.milvus.collection,
                   "dense_dim": s.milvus.dense_dim, "strict": s.milvus.strict},
        "embedding": {"provider": s.embedding.provider, "model": s.embedding.model},
        "llm": {"model": s.llm.model, "base_url": s.llm.base_url,
                # 只输出「配没配」，绝不输出 key 本身：这个 dict 会进日志和 /health，要能直接贴进 issue
                "api_key_set": bool(s.llm.api_key)},
        "ingest": {"chunk_size": s.ingest.chunk_size, "overlap": s.ingest.chunk_overlap},
        "ocr": {"provider": s.ocr.provider, "dots_model": s.ocr.dots_model},
        "caption": {"enabled": s.caption.enabled, "model": s.caption.model or s.llm.model},
        "retrieval": {"top_k": s.retrieval.top_k, "rerank": s.retrieval.enable_rerank},
        "graph": {"max_rewrite": s.graph.max_rewrite, "web_fallback": s.graph.enable_web_fallback},
        "wiki": {"enabled": s.wiki.enabled, "root": str(s.wiki.root),
                 "hit_threshold": s.wiki.hit_threshold,
                 "min_coverage": s.wiki.min_coverage},
        "obs": {"enabled": s.obs.enabled, "host": s.obs.host,
                "environment": s.obs.environment, "sample_rate": s.obs.sample_rate,
                # 只输出「配没配」，绝不输出 key 本身（与 llm.api_key_set 同一口径）
                "keys_set": bool(s.obs.public_key and s.obs.secret_key)},
    }


def _env_override_demo() -> None:  # pragma: no cover - 手工排查用
    """打印当前生效的环境变量（排查'我明明配了却不生效'）。"""
    for k, v in sorted(os.environ.items()):
        # 只打本项目的变量：整机环境变量里有别人的密钥、token，全打出来等于泄露
        if k.startswith("RAG_"):
            print(f"{k}={v}")