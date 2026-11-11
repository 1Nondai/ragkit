"""数据接入层：连接器（变更检测）+ 同步状态 + 增量入库。

定位：把"文档从哪来、怎么知道它变了"从入库流水线里拆出来。
流水线只认 LoadedDocument，连接器只负责产出 LoadedDocument 与变更清单，
换数据源（本地目录 / WebDAV / 对象存储 / 飞书）不改下游任何代码。
"""

from ragkit.connectors.base import ChangeRecord, ChangeType, SourceConnector
from ragkit.connectors.local import LocalDirConnector
from ragkit.connectors.state import SyncStateStore
from ragkit.connectors.sync import incremental_sync

__all__ = [
    "ChangeRecord",
    "ChangeType",
    "LocalDirConnector",
    "SourceConnector",
    "SyncStateStore",
    "incremental_sync",
]
