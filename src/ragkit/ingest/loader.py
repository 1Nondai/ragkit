"""
文档加载：把原始文件变成"带标题路径的段落"。

设计取舍：不依赖 unstructured / poppler 那套重依赖
    course 版用 `UnstructuredMarkdownLoader(mode="elements")`，效果好但：
      - 依赖 poppler / tesseract / 模型权重，装一次几百 MB；
      - 解析结果里 metadata 字段随版本变化（parent_id / category / element_id），
        下游 `merge_title_content` 强依赖这些字段，升级一次就崩一次。
    企业级要求"换机器能一键跑起来"，所以这里用**标准库解析 Markdown**，
    标题层级自己维护。将来要接复杂 PDF/扫描件，再按同样接口加一个
    `PdfLoader` 即可（加载器只负责产出 Section，下游不动）。

产出的数据结构：
    Section(text=..., title_path=["产品", "规格"], level=2, metadata={...})
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

# 只认行首的 #（前面有空格不算标题），并要求 # 后有空白：
# 这样 "#话题" 这种标签、缩进过的代码注释都不会被误判成标题
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
#                        ---------    ------
#                          group(1)    group(2)
# 代码围栏有两种写法（``` 和 ~~~），都要认
_FENCE_RE = re.compile(r"^\s*(```|~~~)")

# 白名单而不是黑名单：只有明确认识的后缀才解析，避免把 .pyc/.png 当文本读进来
SUPPORTED_SUFFIX = {".md", ".markdown", ".txt"}

# 文档级 front-matter（可选）：--- 包围的键值对，目前只认 acl（权限组，逗号分隔）
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)


@dataclass
class Section:
    """一个"标题下的连续正文块"。"""

    text: str
    title_path: list[str] = field(default_factory=list)
    level: int = 0
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def title(self) -> str:
        """用 ' -> ' 连接标题路径，作为引用里显示的标题。"""
        # 用 " -> " 而不是 "/" 或 " > "：标题本身常含斜杠（如"并发/并行"），
        # 箭头不会和标题内容撞车，也不会在引用里被误读成路径
        return " -> ".join(self.title_path) if self.title_path else ""

    def is_empty(self) -> bool:
        return not self.text.strip()


@dataclass
class LoadedDocument:
    """一个文件的解析结果。"""

    source: str                      # 绝对路径
    filename: str
    filetype: str
    sections: list[Section] = field(default_factory=list)

    @property
    def section_count(self) -> int:
        return len(self.sections)


def _strip_fences(lines: Iterable[str]) -> list[str]:
    """丢掉 ``` 代码块内容：因为代码块会严重稀释 embedding 的语义密度。"""
    out: list[str] = []
    in_fence = False
    for line in lines:
        if _FENCE_RE.match(line):
            # 用"翻转状态"而不是"找下一个围栏"：``` 在 md 里必然成对出现，逐行翻转最省事，
            # 也不会被块内的嵌套写法骗到
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    return out


def parse_markdown(text: str, *, drop_code_blocks: bool = True) -> list[Section]:
    """解析 Markdown 文本为 Section 列表（维护标题栈）。"""
    lines = text.splitlines() # ['a', 'b']（不留空）
    #检查文本中是否有代码块
    if drop_code_blocks:
        lines = _strip_fences(lines)

    sections: list[Section] = []    # 最终输出的 Section 列表
    title_stack: list[str] = []       # 标题栈，维护当前标题的层级路径
    buffer: list[str] = []            # 收集当前 Section 的正文行
    current_level = 0                 # 当前标题的级别（1-6 级标题）

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(
                Section(text=body, title_path=list(title_stack), level=current_level)
            )
        buffer.clear() #填完之后清空缓冲区，为下一段正文做准备

    for line in lines:
        m = _HEADING_RE.match(line)
        if m:
            # 遇到新标题先把上一段缓冲刷出去：不刷的话，下一节的正文会被追加到上一节里
            flush()
            level = len(m.group(1)) #就是计算#的个数来判断标题的层级
            # 三道处理各管一件事：先去首尾空白、再切掉尾部手写的 #（"## 标题 ##" 是合法写法），
            # 切完可能又露出空白，所以最后还要再 strip 一次
            title = m.group(2).strip().strip("#").strip()
            # 标题栈：同级或更高级的标题要弹出栈
            while len(title_stack) >= level:
                title_stack.pop()
            title_stack.append(title)
            current_level = level
            continue
        buffer.append(line)

    flush() #再次刷新缓冲区，把最后一段正文也加到 sections 里

    # 没有任何标题的文档：整篇作为一个 Section，标题用文件名占位
    # 整篇没有标题（或只有代码块被过滤光）时 sections 会是空的：
    # 这里兜底成整篇一块，否则这个文件等于没入库，而且日志里看不出来
    if not sections:
        body = "\n".join(lines).strip()
        if body:
            sections.append(Section(text=body, title_path=[], level=0))
    return sections


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """解析文档头部的 front-matter，返回 (元数据, 去掉头部后的正文)。

    格式：文件最前面一对 --- 包围的键值行，目前只认 acl：
        ---
        acl: public,ops
        ---
    不匹配就原样返回（{} , text），对普通文档零影响。
    """
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip().lower()
        if key == "acl":
            meta["acl"] = value.strip()
    return meta, text[m.end():]


def load_file(path: Path, *, drop_code_blocks: bool = True) -> LoadedDocument:
    """加载单个文件。未知后缀按纯文本处理。"""
    path = Path(path)
    if not path.exists():
        #raise抛出异常
        raise FileNotFoundError(f"文件不存在: {path}")
    #path.suffix.lower() 把文件后缀转换为小写，方便比较
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIX:
        raise ValueError(f"暂不支持的文件类型: {suffix}（支持 {sorted(SUPPORTED_SUFFIX)}）")

    # errors="ignore" 错误策略，，就是跳过无法解码的字符，
    text = path.read_text(encoding="utf-8", errors="ignore")
    front, text = parse_front_matter(text)
    sections = parse_markdown(text, drop_code_blocks=drop_code_blocks) if suffix in {
        ".md", ".markdown"
    } else [Section(text=text.strip(), title_path=[], level=0)]

    # front-matter 里的 acl 解析成列表，写进每个 Section（检索时按组前置过滤）
    acl_groups = [g.strip() for g in front.get("acl", "").split(",") if g.strip()]
    for s in sections:
        # 给每个 Section 添加元数据在metadata字段里
        s.metadata.update(
            {"source": str(path), "filename": path.name, "filetype": suffix.lstrip(".")}
        )
        if acl_groups:
            s.metadata["acl"] = acl_groups
    return LoadedDocument(
        source=str(path), filename=path.name, filetype=suffix.lstrip("."), sections=sections
    )


def iter_files(data_dir: Path, suffixes: Iterable[str] | None = None) -> list[Path]:
    """递归扫描目录，返回按名称排序的文件列表（顺序稳定 = 入库可复现）。"""
    allow = {s.lower() for s in (suffixes or SUPPORTED_SUFFIX)}
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")
    # rglob("*") 递归遍历所有层级；sorted 让入库顺序稳定（同样数据每次跑结果一致）
    return sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in allow)


def load_directory(data_dir: Path, **kwargs) -> list[LoadedDocument]:
    """加载目录下所有支持的文件；单文件失败只记录不中断（批量入库的基本要求）。"""
    from ragkit.logging_setup import get_logger

    log = get_logger("ingest.loader")
    docs: list[LoadedDocument] = []
    for path in iter_files(data_dir):
        try:
            docs.append(load_file(path, **kwargs))
        # 宽泛捕获是设计选择：一个坏文件不能拖垮整批入库；
        # ruff 的 BLE001（禁止裸 except）在这里显式豁免，因为降级就是需求
        except Exception as exc:  # noqa: BLE001
            log.warning("加载失败，已跳过: %s (%s)", path.name, exc)
    return docs
