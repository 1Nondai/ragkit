"""
切片：把 Section 切成"可检索的语义单元"，并生成稳定标识。

三条经验（都来自实际调参）：
  1. **按结构切，不按字数硬切**：先按标题切，再对超长段落递归切。
     纯按字数切会把"问题-答案"从中间劈开，检索到上半段等于没检索到。
  2. **重叠必须有但不能太多**：overlap 取 chunk_size 的 10%~20%。
     没有重叠时，跨块的答案会丢；超过 20% 时，重复内容挤占 top_k 名额。
  3. **块要有稳定 ID**：内容哈希做主键，重复导入不会产生重复数据
     （这是"幂等入库"的前提，否则每次重建数据都翻倍）。

metadata 字段契约（所有生产 chunk 的地方都必须遵守，缺失时检索侧按默认值兜底）：
  modality   : "text" | "image"（默认 "text"）——检索/过滤用
  image_path : 图片相对路径（图片块必有；文本块为 ""）
  page       : 页码，从 1 开始；0 表示"没有页码"（md 等非扫描文档）
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ragkit.ingest.loader import LoadedDocument

# 递归分隔符：先按段落 → 再按句子 → 再按标点 → 最后按字符
_SEPARATORS = ["\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", "；", "; ", "，", ", ", " "]


@dataclass
class Chunk:
    """最小检索单元。"""

    text: str
    # 元数据用普通 dict 而不是再建一个 dataclass：Milvus 只存 key-value，
    # 而且每个阶段（loader→pdf_loader→pipeline）都会往里加字段，dict 改动最小
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        """本块的主键（内容指纹），幂等入库与 wiki 反查都靠它。"""
        return str(self.metadata.get("chunk_id", ""))


def _split_once(text: str, size: int, overlap: int) -> list[str]:
    """单层递归切分：找不到分隔符时按长度硬切（兜底）。"""
    if len(text) <= size:
        return [text]

    for sep in _SEPARATORS:
        #这里是如果切割符在文本里，就按切割符切分
        if sep in text:
            parts = text.split(sep)
            # 把分隔符拼回去（只拼非空白分隔符，避免把 \n 吃掉）
            keep = sep.strip()  #这个时候keep是一个空字符串
            merged = [p + keep for p in parts[:-1]] + [parts[-1]] if keep else parts
            return [p for p in merged if p.strip()]
    # 没有任何分隔符：按长度滑窗
    # overlap 的实现方式就是这个步长：每次前进 size-overlap 个字符，相邻窗口天然共享尾巴
    # max(1, ...) 防 size<=overlap 时步长为 0 变成死循环
    step = max(1, size - overlap)
    return [text[i : i + size] for i in range(0, len(text), step)]


def recursive_split(text: str, size: int, overlap: int) -> list[str]:
    """递归切分：大块 → 小块，直到每块都 <= size。"""
    if len(text) <= size:
        # 空串返回 [] 而不是 [""]：空块一旦进库，检索会命中一条空文本，且白占一个 top_k 名额
        return [text.strip()] if text.strip() else []

    pieces = _split_once(text, size, overlap)
    out: list[str] = []
    for piece in pieces:
        if len(piece) <= size:
            if piece.strip():
                out.append(piece.strip())
        else:
            out.extend(recursive_split(piece, size, overlap))
    # 先把大块切细、再把相邻小块拼回去：只切不拼会得到一堆几十字的碎片，
    # 语义密度太低，embedding 基本抓不住主题
    return _merge_with_overlap(out, size, overlap)

    #Sequence[str] 表示 pieces 是一个字符串序列，比如 list 或 tuple
def _merge_with_overlap(pieces: Sequence[str], size: int, overlap: int) -> list[str]:
    """相邻小块合并到接近 size，并按 overlap 回带上一块的尾部。

    为什么要回带：切分时句子被截断，回带能让每块的开头有上文，
    检索命中时上下文是完整的。
    """
    if overlap <= 0:
        return list(pieces)

    merged: list[str] = []
    for piece in pieces:
        # 只在"拼完不超过 size"时才合并：超过就不拼，否则会切出超长块把 embedding 截断
        if merged and len(merged[-1]) + len(piece) <= size:
            merged[-1] = merged[-1] + " " + piece
        else:
            if merged:
                # 回带上一块的尾部 overlap 个字符：句子被切开时，下一块开头才有上文
                tail = merged[-1][-overlap:]
                # startswith() 方法检查字符串是否以指定的前缀开头，如果现在这个文档的段落里有上一段尾巴，就不要重复加
                piece = tail + piece if not piece.startswith(tail) else piece
            merged.append(piece)
    return merged


def _normalize_for_hash(text: str) -> str:
    """归一化：去空白差异，避免"多了个空格"就生成新 chunk。"""
    return re.sub(r"\s+", " ", (text or "").strip())


def make_chunk_id(text: str, title: str = "", filename: str = "") -> str:
    """内容指纹：chunk 的主键。

    为什么把 title/filename 也算进去：
        不同文件里可能有完全相同的段落（模板化文档很常见），
        只哈希正文会让它们互相覆盖，导致"某份文档的段落查不到"。
    """
    raw = f"{filename}|{title}|{_normalize_for_hash(text)}"
    # hexdigest() 转十六进制字符串；截 32 位足够唯一，也比 40 位省空间
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:32]


def chunk_sections(
    doc: LoadedDocument,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    min_chunk_chars: int = 30,
) -> list[Chunk]:
    """把文档的 Section 切成 Chunk（带标题路径与稳定 ID）。"""
    chunks: list[Chunk] = []
    for idx, section in enumerate(doc.sections):
        title = section.title
        pieces = recursive_split(section.text, chunk_size, chunk_overlap)
        # 在循环外算一次：一个 section 的所有 piece 模态相同，没必要每块都查 dict
        is_image = section.metadata.get("modality") == "image"
        for order, piece in enumerate(pieces):
            text = piece.strip()
            # 图片块豁免最短长度：图注可能只有"图 3-2"几个字，但块本身必须入库
            if not is_image and len(text) < min_chunk_chars:
                continue
            chunks.append(
                Chunk(
                    text=text,
                    metadata={
                        # section.metadata 是基底：kb 标签、modality/image_path/page 等
                        # 都由上游（pipeline / pdf_loader）写在这里，必须透传
                        **section.metadata,
                        "chunk_id": make_chunk_id(text, title, doc.filename),
                        # doc_id 用文件路径算、不用内容算：同一个文件改了几段，仍算"同一个文档的新版本"，
                        # 用内容算则一改就换 id，没法回答"这个文档现在还有哪些块"
                        "doc_id": hashlib.sha1(doc.source.encode("utf-8")).hexdigest()[:16],
                        "source": doc.source,
                        "filename": doc.filename,
                        "filetype": doc.filetype,
                        "title": title,
                        "category": section.metadata.get("category", "content"),
                        "section_index": idx,
                        # 全局连续序号（跨 section 累加）：引用编号、排序、排障定位都用它
                        "chunk_index": len(chunks),
                        # 本 section 内的第几块：同一标题被切碎时，用它还原原始顺序
                        "order": order,
                        # 存字符数：评测时按长度看"召回的是长块还是碎片"，不用每次都重算
                        "chars": len(text),
                        "modality": section.metadata.get("modality", "text"),
                        "image_path": section.metadata.get("image_path", ""),
                        "page": section.metadata.get("page", 0),
                    },
                )
            )
    return chunks


def chunk_documents(
    docs: Sequence[LoadedDocument], *, chunk_size: int = 800, chunk_overlap: int = 120,
    min_chunk_chars: int = 30,
) -> list[Chunk]:
    """批量切片 + 按 chunk_id 去重（幂等入库的关键一步）。"""
    seen: set[str] = set()
    out: list[Chunk] = []
    for doc in docs:
        for chunk in chunk_sections(
            doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            min_chunk_chars=min_chunk_chars,
        ):
            # 同一批文档里可能有完全相同的块（目录页和正文重复、多份文档共用一段），只留第一份
            if chunk.chunk_id in seen:
                continue
            seen.add(chunk.chunk_id)
            # 去重之后再重排序号，否则跳过的块会在 chunk_index 上留下空洞
            chunk.metadata["chunk_index"] = len(out)
            out.append(chunk)
    return out
