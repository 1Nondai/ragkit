"""连接器抽象：数据源 → 变更清单 → 文档。

为什么不用"每次全量加载"：企业语料是持续变化的（每天有增删改），
全量重建既慢又会把向量库写穿。连接器只报"哪些文件变了"，
同步层据此决定"删哪些旧块、重嵌哪些新块"，embedding 成本只花在变化上。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from ragkit.ingest.loader import LoadedDocument


class ChangeType(str, Enum):
    """一条变更的类型。"""

    ADDED = "added"
    MODIFIED = "modified"
    DELETED = "deleted"


@dataclass
class ChangeRecord:
    """一条变更记录。

    source 是数据源内的稳定标识（本地连接器用绝对路径；
    对象存储连接器用 object key）。上层只用它做删除与状态记账，
    不假设它是文件系统路径。
    """

    source: str
    filename: str
    change: ChangeType


@runtime_checkable
class SourceConnector(Protocol):
    """数据源连接器最小接口。

    约定：list_changes() 是纯读操作（只算差异，不改状态）；
    状态的推进由 sync 层在"确认写库成功"之后显式 commit，
    这样中途崩掉下次还能重放同一批变更（断点语义）。
    """

    name: str

    def list_changes(self) -> list[ChangeRecord]: ...

    def fetch(self, source: str) -> LoadedDocument: ...

    def commit(self, sources: list[str]) -> None: ...
