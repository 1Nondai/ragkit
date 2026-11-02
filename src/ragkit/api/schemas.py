"""
接口契约（pydantic 模型）。

为什么单独放：
    请求/响应模型是**对外契约**，要能被前端和文档直接引用（FastAPI 能自动生成
    OpenAPI）。把它们和路由逻辑分开，改接口结构时不会动到业务逻辑。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    session_id: str = Field(default="default", description="会话 ID（多轮用）")
    kb_name: str | None = Field(default=None, description="指定知识库；None=自动路由")


class Citation(BaseModel):
    source: str = ""
    title: str = ""
    chunk_id: str = ""
    score: float = 0.0
    image_path: str = ""


class Hit(BaseModel):
    source: str = ""
    title: str = ""
    score: float = 0.0
    image_path: str = ""


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    hits: list[Hit] = Field(default_factory=list)
    route: str = ""
    grounded: bool = False
    confidence: float = 0.0
    timings_ms: dict[str, float] = Field(default_factory=dict)
    trace: list[str] = Field(default_factory=list)


class SearchRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)


class SearchImageRequest(BaseModel):
    """图搜图：image_base64 为纯 base64（不带 data: 前缀）。"""

    image_base64: str = Field(..., min_length=1, description="图片的 base64 编码")
    top_k: int | None = Field(default=None, ge=1, le=50)


class SearchResponse(BaseModel):
    query: str
    hits: list[dict[str, Any]] = Field(default_factory=list)
    elapsed_ms: float = 0.0


class IngestRequest(BaseModel):
    data_dir: str = Field(default="data/raw", description="要入库的文档目录")
    recreate: bool = Field(default=False, description="是否删集合重建（换模型时必须 True）")


class IngestResponse(BaseModel):
    files: int = 0
    sections: int = 0
    chunks: int = 0
    written: int = 0
    skipped_files: int = 0
    elapsed_ms: float = 0.0
    collection: str = ""
    embedded_dim: int = 0


class HealthResponse(BaseModel):
    status: str = "ok"
    env: str = "development"
    store: str = ""
    doc_count: int = 0
    config: dict[str, Any] = Field(default_factory=dict)
