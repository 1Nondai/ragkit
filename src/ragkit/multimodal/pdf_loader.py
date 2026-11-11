"""
PDF 解析器：PDF → LoadedDocument（文本块 + 图片块）。

三层降级（由 ocr 是否配置决定，永不因 OCR 挂掉而中断入库）：
  1. ocr=None     ：只抽文本层（PyMuPDF get_text），每页一个 section，
                    标题启发式取首行短句；
  2. ocr 返回 []  ：同样回落文本层（OCR 服务挂了/解析坏了都走这条）；
  3. ocr 正常     ：按版面块组 section；Picture 块裁图落盘 + 生成描述，
                    产出 modality=image 的图片块。

坐标约定：OcrBlock.bbox 与"喂给 OCR 的那张 PNG"同坐标系（本页渲染图）。
因此裁图必须在同一张渲染图上进行 —— 渲染一次，全程复用。
"""

from __future__ import annotations

import io
import logging
from collections.abc import Callable
from pathlib import Path

from ragkit.ingest.loader import LoadedDocument, Section
from ragkit.multimodal.captioner import Captioner
from ragkit.multimodal.image_store import ImageStore
from ragkit.multimodal.ocr_client import OcrBlock, OcrClient

log = logging.getLogger("ragkit.multimodal.pdf_loader")

# 图片类版面块
FIGURE_CATEGORIES = {"Picture", "Figure", "Image"}
# 正文类版面块（按阅读顺序组进文本流）
TEXT_CATEGORIES = {"Text", "Title", "Section-header", "List-item",
                   "Caption", "Footnote", "Page-header", "Page-footer"}
# 表格/公式：文字照收（HTML/LaTeX 也是可检索文本），但 category 单独标注
SPECIAL_CATEGORIES = {"Table", "Formula"}

_TITLE_MAX_CHARS = 40  # 文本层标题启发式：首行不超过这个长度才算标题（长句当正文）


class PdfLoader:
    """把单个 PDF 解析成 LoadedDocument。

    blocks_cache：{页码: [OcrBlock]}。用于离线回放已有解析结果
    （例如 dots.ocr 提前跑好的 JSON），不必连 OCR 服务。
    """

    def __init__(
        self,
        ocr: OcrClient | None = None,
        *,
        image_store: ImageStore | None = None,
        captioner: Captioner | None = None,
        dpi: int = 150, #渲染图片的 DPI分辨率越高，图片越清晰
    ) -> None:
        self.ocr = ocr
        self.image_store = image_store
        self.captioner = captioner
        self.dpi = dpi

    # ---- 主入口 ----

    def load(
        self, path: Path, *, blocks_cache: dict[int, list[OcrBlock]] | None = None
    ) -> LoadedDocument:
        """解析整个 PDF；blocks_cache 可离线回放已解析的版面块。

        用法：doc = PdfLoader(ocr=None, image_store=store).load(Path("a.pdf"))
              doc.sections  # 文本块 + 图片块（metadata 带 modality / image_path / page）
        """
        import pymupdf as fitz  # 惰性导入（2.x 起官方名是 pymupdf，fitz 别名已弃用）

        path = Path(path)
        doc = fitz.open(str(path))
        sections: list[Section] = []
        try:
            for i, page in enumerate(doc):
                page_no = i + 1
                # 先查缓存：有已解析结果就直接回放，不重复烧 GPU 时间（也方便离线复测）
                blocks = (blocks_cache or {}).get(page_no)
                png: bytes | None = None
                # 只有「没缓存 + 配了 OCR」才渲染：渲染整页图是 CPU 大头，没 OCR 时纯属浪费
                if blocks is None and self.ocr is not None:
                    png = self._render(page)
                    blocks = self.ocr.parse_page(png, page_no)
                if blocks:
                    # 只在真有 Picture 块时才渲染（省 CPU）；有 png 就复用
                    # 默认参数绑定是为了把值钉死，防循环变量晚绑定（B023）
                    renderer: Callable[[], bytes]
                    if png is None:
                        # 默认参数把当前 page 钉死：闭包晚绑定会让所有页都拿到最后一次循环的 page（ruff B023）
                        renderer = lambda p=page: self._render(p)  # noqa: E731
                    else:
                        renderer = lambda _png=png: _png  # noqa: E731
                    made = self._blocks_to_sections(blocks, renderer, page_no)
                    if made:
                        sections.extend(made)
                        continue
                    log.warning("第 %d 页版面块为空，回退文本层", page_no)
                # OCR 不可用 / 失败 / 无有效块：文本层兜底
                section = self._text_layer_section(page, page_no)
                if section is not None:
                    sections.append(section)
        finally:
            # 放在 finally 里：解析中途抛异常也要关文档，否则 Windows 上句柄不释放，
            # 下次覆盖同名 PDF 会直接 PermissionError
            doc.close()
        return LoadedDocument(
            source=str(path), filename=path.name, filetype="pdf", sections=sections
        )

    # ---- 渲染与裁图 ----

    def _render(self, page) -> bytes:
        # pymupdf 是 PyMuPDF 的官方包名（老写法 import fitz 已弃用）；
        # 惰性导入：没装 PyMuPDF 也能 import 本模块，只有真解析 PDF 时才要求
        import pymupdf as fitz

        # PDF 坐标系以 72dpi 为单位，所以缩放系数 = 目标 dpi / 72；
        # 渲染出来的这张图同时也是裁图的画布，OCR 的 bbox 就是它的像素坐标
        pix = page.get_pixmap(matrix=fitz.Matrix(self.dpi / 72, self.dpi / 72))
        return pix.tobytes("png")

    @staticmethod
    def _crop(png: bytes, bbox: tuple[float, float, float, float] | None) -> bytes | None:
        """从渲染图里按 bbox 裁出图片；越界钳到画布内，非法 bbox 返回 None。"""
        if bbox is None:
            return None
        from PIL import Image

        x1, y1, x2, y2 = (float(v) for v in bbox)
        try:
            image = Image.open(io.BytesIO(png))
            x1 = max(0.0, min(x1, image.width))
            x2 = max(0.0, min(x2, image.width))
            y1 = max(0.0, min(y1, image.height))
            y2 = max(0.0, min(y2, image.height))
            # 小于 4 像素当噪声：版面模型经常输出细线框，裁出来就是一条黑边，肉眼和检索都没意义
            if x2 - x1 < 4 or y2 - y1 < 4:  # 太小 = 噪声块
                return None
            buf = io.BytesIO()
            image.crop((x1, y1, x2, y2)).save(buf, format="PNG")
            return buf.getvalue()
        except Exception as exc:  # noqa: BLE001 —— 裁图失败只影响这一个图块
            log.warning("裁图失败: %s", exc)
            return None

    # ---- 版面块 → sections ----

    def _blocks_to_sections(
        self,
        blocks: list[OcrBlock],
        renderer: Callable[[], bytes],
        page_no: int,
    ) -> list[Section]:
        sections: list[Section] = []
        title_path: list[str] = []
        buffer: list[str] = []
        last_text = ""  # 供图片描述当"周边上下文"用

        def flush_text() -> None:
            """把缓冲区里的正文块收成一个 Section（遇到标题/图片时调用）。"""
            # nonlocal：在闭包里修改外层函数的变量（既不是全局，也不是本函数局部）
            nonlocal last_text
            text = "\n\n".join(b for b in buffer if b.strip()).strip()
            if text:
                sections.append(
                    Section(
                        text=text,
                        title_path=list(title_path),
                        level=len(title_path),
                        metadata={"modality": "text", "page": page_no, "category": "content"},
                    )
                )
                last_text = text
            buffer.clear()

        for b in blocks:
            #OCR 返回空字符串时默认为 "Text" 所以用 or "Text" 处理空字符串
            category = b.category or "Text"
            if category in ("Title", "Section-header"):
                flush_text()
                clean = b.text.strip().lstrip("#").strip()
                if clean:
                    if category == "Title":
                        title_path = [clean]
                    elif title_path:
                        title_path = title_path[:1] + [clean]
                    else:
                        title_path = [clean]
            elif category in TEXT_CATEGORIES:
                if b.text.strip():
                    buffer.append(b.text.strip())
            #表格/公式独立成 Section，不混入正文 buffer
            elif category in SPECIAL_CATEGORIES:
                flush_text()
                if b.text.strip():
                    sections.append(
                        Section(
                            text=b.text.strip(),
                            title_path=list(title_path),
                            level=len(title_path),
                            metadata={
                                "modality": "text",
                                "page": page_no,
                                "category": "table" if category == "Table" else "formula",
                            },
                        )
                    )
            elif category in FIGURE_CATEGORIES:
                flush_text()
                img_section = self._figure_section(b, renderer, page_no, title_path, last_text)
                if img_section is not None:
                    sections.append(img_section)
        flush_text()
        return sections

    def _figure_section(
        self,
        block: OcrBlock,
        renderer: Callable[[], bytes],
        page_no: int,
        title_path: list[str],
        context: str,
    ) -> Section | None:
        """Picture 块 → 一个 modality=image 的 Section。

        裁不出图（无 image_store / 裁剪失败）也照样产出 section：
        文字信息（图注）不丢，只是没有 image_path —— 降级优先。
        """
        image_bytes = self._crop(renderer(), block.bbox)
        rel_path = ""
        if image_bytes and self.image_store is not None:
            try:
                rel_path = self.image_store.save(image_bytes).rel_path
            except Exception as exc:  # noqa: BLE001
                log.warning("图片落盘失败（page=%s）: %s", page_no, exc)
                image_bytes = None
        description = ""
        if image_bytes and self.captioner is not None:
            description = self.captioner.describe(image_bytes, context[-200:])

        caption = (block.text or "").strip()
        parts = [p for p in (f"[图片] {caption}" if caption else "[图片]", f"[描述] {description}") if p and p.strip()]
        text = "\n".join(parts)
        # 标题路径带上页码：同一张图出现在不同页时 chunk_id 不互相覆盖
        fig_title = caption[:30] or f"图 P{page_no}"
        return Section(
            text=text,
            title_path=title_path + [f"{fig_title} (P{page_no})"],
            level=len(title_path) + 1,
            metadata={
                "modality": "image",
                "image_path": rel_path,
                "page": page_no,
                "category": "figure",
            },
        )

    # ---- 文本层兜底 ----

    @staticmethod
    def _text_layer_section(page, page_no: int) -> Section | None:
        text = (page.get_text("text") or "").strip()
        if not text:
            return None
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        title_path: list[str] = []
        if lines and len(lines[0]) <= _TITLE_MAX_CHARS and not lines[0].endswith(("。", ".", "！", "!")):
            title_path = [lines[0]]
            body_lines = lines[1:]
        else:
            body_lines = lines
        return Section(
            text="\n".join(body_lines),
            title_path=title_path,
            level=len(title_path),
            metadata={"modality": "text", "page": page_no, "category": "content"},
        )
