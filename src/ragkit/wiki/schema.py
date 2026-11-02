"""
Wiki 页面模型与 frontmatter 读写。

为什么自己写 frontmatter 序列化，而不是用 PyYAML：
    依赖越少，"离线可跑"越稳。本项目只写、只读**自己产出的**那几种字段，
    不需要完整 YAML（别把它当通用 YAML 解析器用——这是刻意的最小实现）。

页面字段对应 llm-wiki 约定的质量信号：
    confidence  —— high/medium/low，低置信页面不允许直答（见 router 的第二道门）
    contested   —— 有未解冲突时置 true，宁可多查一次检索也不拿争议结论当定论
    volatile    —— 易腐化知识（版本/价格/API），需要按 updated 判断是否过期
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

REQUIRED_FIELDS = ("title", "type", "created", "updated", "tags", "sources")

_FM_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)


@dataclass
class WikiPage:
    """一个概念/实体页。"""

    slug: str
    title: str
    body: str = ""
    type: str = "concept"                 # concept / entity / comparison / query / summary
    tags: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)   # "文件名#chunk_id"
    created: str = ""
    updated: str = ""
    confidence: str = "high"              # high / medium / low
    contested: bool = False
    volatile: bool = False
    aliases: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)     # 出链（slug）

    # ---- 序列化 ----

    def to_markdown(self) -> str:
        """渲染成带 front-matter 的 md 页面（落盘用）。"""
        fm = [
            "---",
            f"title: {self.title}",
            f"slug: {self.slug}",
            f"type: {self.type}",
            f"created: {self.created}",
            f"updated: {self.updated}",
            f"confidence: {self.confidence}",
            f"contested: {str(self.contested).lower()}",
            f"volatile: {str(self.volatile).lower()}",
            f"tags: [{', '.join(self.tags)}]",
            f"sources: [{', '.join(self.sources)}]",
        ]
        if self.aliases:
            fm.append(f"aliases: [{', '.join(self.aliases)}]")
        fm.append("---")
        return "\n".join(fm) + "\n\n" + self.body.strip() + "\n"

    @classmethod
    def from_markdown(cls, slug: str, text: str) -> WikiPage:
        """解析本项目写出的格式（缺失字段给默认值，不抛异常）。"""
        match = _FM_RE.match(text)
        meta: dict[str, str] = {}
        body = text
        if match:
            body = match.group(2)
            for line in match.group(1).splitlines():
                if ":" not in line:
                    continue
                key, _, value = line.partition(":")
                meta[key.strip()] = value.strip()

        def _list(raw: str) -> list[str]:
            raw = raw.strip().strip("[]")
            return [x.strip() for x in raw.split(",") if x.strip()]

        return cls(
            slug=meta.get("slug", slug),
            title=meta.get("title", slug),
            body=body.strip(),
            type=meta.get("type", "concept"),
            tags=_list(meta.get("tags", "")),
            sources=_list(meta.get("sources", "")),
            created=meta.get("created", ""),
            updated=meta.get("updated", ""),
            confidence=meta.get("confidence", "high"),
            contested=meta.get("contested", "false").lower() == "true",
            volatile=meta.get("volatile", "false").lower() == "true",
            aliases=_list(meta.get("aliases", "")),
            links=sorted(set(re.findall(r"\[\[([^\]]+)\]\]", body))),
        )

    # ---- 校验 ----

    def missing_fields(self) -> list[str]:
        """lint 用：返回缺失的必填字段。"""
        missing = []
        for name in REQUIRED_FIELDS:
            if not getattr(self, name, None):
                missing.append(name)
        return missing

    def summary(self, limit: int = 80) -> str:
        """index.md 用的一句话摘要（取正文第一句）。"""
        first = re.split(r"[。！？\n]", self.body.strip(), maxsplit=1)[0]
        return (first[:limit] + "…") if len(first) > limit else first

    def is_stale(self, today: str, stale_days: int = 90) -> bool:
        """易腐化页面 + 超过 stale_days 未更新 = 过期（第三/四道门用）。"""
        if not self.volatile or not self.updated:
            return False
        from datetime import date

        try:
            updated = date.fromisoformat(self.updated[:10])
            now = date.fromisoformat(today[:10])
        except ValueError:
            return False
        return (now - updated).days > stale_days


def safe_slug(title: str, max_len: int = 60) -> str:
    """把标题转成文件名安全的 slug（保留中文，去掉路径分隔符与空白）。"""
    slug = re.sub(r"[\\/:*?\"<>|\s]+", "-", title.strip())
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    return (slug or "untitled")[:max_len]
