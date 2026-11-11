"""
入库流水线：目录 → 加载 → 切片 → 向量化 → 写入。

工程要求（面试加分项）：
  - **幂等**：重复跑不会翻倍（chunk_id 去重 + upsert）；
  - **可观测**：返回统计信息（文件/切片/写库数、耗时）；
  - **容错**：单个文件解析失败只跳过不中断；
  - **可重建**：`recreate=True` 时删集合重建 —— 换 embedding 模型必须这样做，
    因为向量维度/语义空间变了，旧向量全部失效。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ragkit.embeddings import Embeddings, ImageEmbeddings
from ragkit.ingest.chunker import Chunk, chunk_documents
from ragkit.ingest.loader import LoadedDocument, load_directory
from ragkit.logging_setup import get_logger
from ragkit.retrieval.protocol import VectorStore

# 只做类型标注引用：pipeline 不能在模块级 import pdf_loader ——
# pdf_loader → ingest.loader → ingest/__init__ → ingest.pipeline 会成环
if TYPE_CHECKING:
    from ragkit.multimodal.pdf_loader import PdfLoader

log = get_logger("ingest.pipeline")


@dataclass
class IngestStats:
    """入库统计。"""
    files: int = 0              # 成功加载的文件数
    sections: int = 0           # 解析出的段落数
    chunks: int = 0             # 切分出的 chunk 数
    written: int = 0            # 实际写入数据库的 chunk 数
    skipped_files: int = 0      # 跳过的文件数（如 PDF 解析失败、文件类型不支持）
    elapsed_ms: float = 0.0     # 整个入库流程耗时（毫秒）
    collection: str = ""        # 目标集合名称
    embedded_dim: int = 0       # 向量维度（从实际向量计算，而非配置值）
    image_vectors: int = 0      # 图片向量数量

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的统计（CLI / API 直接输出）。"""
        return {
            "files": self.files,
            "sections": self.sections,
            "chunks": self.chunks,
            "written": self.written,
            "skipped_files": self.skipped_files,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "collection": self.collection,
            "embedded_dim": self.embedded_dim,
            "image_vectors": self.image_vectors,
        }


class IngestPipeline:
    """入库流水线。"""

    def __init__(
        self,
        store: VectorStore,
        embeddings: Embeddings,
        *,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        min_chunk_chars: int = 30,
        batch_size: int = 32, #最大批量大小
        kb: str | None = None,
        default_acl: str = "public",
        pdf_loader: PdfLoader | None = None,
        image_root: Path | None = None,
    ) -> None:
        self.store = store
        self.embeddings = embeddings
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_chars = min_chunk_chars
        self.batch_size = batch_size
        # kb 标签：多知识库隔离用（写进 metadata，检索时可按 kb 过滤）
        self.kb = kb
        # 默认权限组：文档没写 front-matter acl 时统一打这个组（检索按组前置过滤）
        self.default_acl = default_acl
        # 多模态 PDF 解析器；None 时只处理 md/txt（PDF 计入 skipped_files）
        self.pdf_loader = pdf_loader
        # 图片根目录：入库时读图文件算图片向量（图搜图）；None 则跳过图片向量
        self.image_root = Path(image_root) if image_root else None

    # ---- 分阶段接口（便于单独测试与调参）----

    def load(self, data_dir: Path) -> list[LoadedDocument]:
        """加载 md/txt；配了 pdf_loader 时一并把 PDF 转成文档对象。"""
        data_dir = Path(data_dir)
        docs = load_directory(data_dir)
        if self.pdf_loader is not None:
            # 排序再解析：入库顺序稳定，chunk_index 和日志才可复现
            for pdf in sorted(data_dir.rglob("*.pdf")):
                try:
                    docs.append(self.pdf_loader.load(pdf))
                except Exception as exc:  # noqa: BLE001 —— 单文件失败只跳过
                    log.warning("PDF 解析失败，跳过 %s: %s", pdf.name, exc)
        log.info("加载完成: %d 个文件, %d 个段落", len(docs), sum(d.section_count for d in docs))
        return docs

    def chunk(self, docs: Sequence[LoadedDocument]) -> list[Chunk]:
        """切块（顺带把 kb 标签写进 section.metadata，随 chunk 透传）。"""
        if self.kb:
            for doc in docs:
                for section in doc.sections:
                    # 写在 section 上而不是 chunk 上：chunker 会把 section.metadata 原样透传，
                    # 一处赋值、该文档所有块都带上 kb
                    section.metadata["kb"] = self.kb
        if self.default_acl:
            for doc in docs:
                for section in doc.sections:
                    # 文档级 front-matter 已给的尊重原文档；没给的统一打默认组
                    section.metadata.setdefault("acl", [self.default_acl])
        chunks = chunk_documents(
            docs,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            min_chunk_chars=self.min_chunk_chars,
        )
        log.info("切片完成: %d 个 chunk（平均 %.0f 字）",
                 len(chunks), sum(len(c.text) for c in chunks) / (len(chunks) or 1))
        return chunks

    def embed(self, chunks: Sequence[Chunk]) -> list[list[float]]:
        """批量向量化（带进度日志）。"""
        texts = [c.text for c in chunks]
        vectors: list[list[float]] = []
        # 分批控制单次 embedding 请求体积（默认 32 条/批）
        for i in range(0, len(texts), self.batch_size):
            vectors.extend(self.embeddings.embed_documents(texts[i : i + self.batch_size]))
            # 每 5 批打一次进度：每批都打会把日志刷满，而不打的话大库入库像卡死
            if (i // self.batch_size) % 5 == 0:
                log.info("向量化进度: %d/%d", len(vectors), len(texts))
        return vectors

    def _embed_images(self, chunks: Sequence[Chunk]) -> tuple[list[list[float] | None] | None, int]:
        """给图片块算图片向量（与 chunks 对齐，文本块位置为 None）。

        三个条件缺一就整体跳过：embedding 不支持图片 / 没配 image_root / 没有图片块。
        单个图读失败只告警，不影响其他块与整条入库。
        """
        # 能力判断放在最前面：不满足就整段跳过，一点 IO 都不做
        if not isinstance(self.embeddings, ImageEmbeddings) or self.image_root is None:
            return None, 0
        out: list[list[float] | None] = []
        n = 0
        for c in chunks:
            vec: list[float] | None = None
            rel = c.metadata.get("image_path") or ""
            if rel:
                try:
                    data = (self.image_root / rel).read_bytes()
                    vec = self.embeddings.embed_image(data)
                    n += 1
                except Exception as exc:  # noqa: BLE001 —— 单个图失败不影响入库
                    log.warning("图片向量失败，跳过 %s: %s", rel, exc)
            # 文本块必须补 None 占位：这个列表要和 chunks 严格一一对齐，
            # 少一个元素就会让后面所有块的图向量错位
            out.append(vec)
        if n:
            log.info("图片向量: %d 个", n)
        # 一张图都没成功就返回 None：让下游走「没有图向量」的分支，而不是写一堆零向量
        return (out if n else None), n

    def embed_images(self, chunks: Sequence[Chunk]) -> tuple[list[list[float] | None] | None, int]:
        """给图片块算图片向量（公开入口，增量同步也用这一份逻辑）。"""
        return self._embed_images(chunks)

    def write(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        image_vectors: Sequence[Sequence[float] | None] | None = None,
    ) -> int:
        """分批写库（批大小受 embedding/写入两端限制）。"""
        written = 0
        for i in range(0, len(chunks), self.batch_size):
            #upsert 如果记录存在就更新，如果不存在就插入
            written += self.store.upsert(
                list(chunks[i : i + self.batch_size]), list(vectors[i : i + self.batch_size]),
                # 切片后再转 list：某些 store 实现会 len() 检查入参，View/生成器不可靠
                list(image_vectors[i : i + self.batch_size]) if image_vectors is not None else None,
            )
        return written

    # ---- 主入口 ----

    def run(self, data_dir: Path, *, recreate: bool = False) -> IngestStats:
        """跑完整流水线。

        Args:
            data_dir: 文档目录（递归扫描 .md/.txt）。
            recreate: 是否删除重建集合（换 embedding 模型时必须为 True）。
        """
        started = time.perf_counter() #高精度时间戳
        data_dir = Path(data_dir)
        if not data_dir.exists():
            raise FileNotFoundError(f"数据目录不存在: {data_dir}")

        import os

        # 用 os.walk 数「目录下所有文件」，而不是数白名单文件：
        # 这样 skipped_files 才反映真实情况（.pdf/.png 没被处理也算 skip）
        file_count = sum(len(files) for _, _, files in os.walk(data_dir))

        # 先建集合、再向量化：维度对不上要马上炸，别等花完 embedding 的钱才失败
        self.store.ensure_collection(dim=self.embeddings.dim, recreate=recreate)

        docs = self.load(data_dir)
        chunks = self.chunk(docs)
        vectors = self.embed(chunks)
        image_vectors, n_image = self._embed_images(chunks)
        written = self.write(chunks, vectors, image_vectors)

        stats = IngestStats(
            files=len(docs),
            sections=sum(d.section_count for d in docs),
            chunks=len(chunks),
            written=written,
            # max(0, ...) 兜底：PDF 解析可能一个文件产出 0 个 doc，理论上不会出现负数，但不能靠假设
            skipped_files=max(0, file_count - len(docs)),
            elapsed_ms=(time.perf_counter() - started) * 1000,
            collection=getattr(self.store, "collection_name", "memory"),
            # 记录实际向量维度而不是配置值：一眼就能发现「模型真实维度和配置不一致」
            embedded_dim=len(vectors[0]) if vectors else 0,
            image_vectors=n_image,
        )
        log.info("入库完成: %s", stats.to_dict())
        return stats
