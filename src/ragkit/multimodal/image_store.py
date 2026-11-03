"""
图片落盘：按内容 md5 命名，幂等去重。

设计决策（面试可讲）：
  1. **按内容去重，不按文件名**：同一张图出现在两个文档/两页里只存一份，
     磁盘只跟"不同图片的数量"成正比；换文档重跑入库也不会翻倍。
  2. **原子写**：先写 .tmp 再 rename。入库是多线程/多进程常见的场景，
     半截文件被读到会导致后续 VLM 描述/回显出错，且极难排查。
  3. **只存路径不存 bytes**：metadata 里放相对路径，检索结果回显时
     由 API 层按路径出图，避免把图片塞进向量库/内存。
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("ragkit.multimodal.image_store")

# 8MB 是视觉模型请求体的现实上限（超了服务端返回 413 或直接断开）；
# 与其发出去被拒，不如本地就判掉
MAX_DATA_URL_BYTES = 8 * 1024 * 1024  # data URL 上限 8MB，超过直接不给图


def image_data_url(abs_path: Path, max_bytes: int = MAX_DATA_URL_BYTES) -> str | None:
    """把本地图片读成 data URL（给视觉模型用）。

    用法：url = image_data_url(root / "images/a.png")  # 失败返回 None，调用方跳过这张图

    返回 None 的情况（调用方跳过这张图，而不是崩）：文件不存在 / 超上限 / 读失败。
    """
    path = Path(abs_path)
    try:
        if not path.exists() or path.stat().st_size > max_bytes:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    # 去掉前导点才能拼进 data:image/<mime>；空后缀按 png 处理（裁图时可能没带后缀）
    suffix = path.suffix.lower().lstrip(".")
    mime = "png" if suffix in ("", "png") else ("jpeg" if suffix in ("jpg", "jpeg") else suffix)
    return f"data:image/{mime};base64," + base64.b64encode(data).decode("ascii")


@dataclass
class StoredImage:
    """落盘结果：相对路径 + md5 + 是否首次写入（统计用）。"""
    rel_path: str   # 相对 data 根的路径，如 "images/3f2a...9c.png"
    md5: str
    is_new: bool    # 首次写入 True；已存在 False（幂等统计用）


class ImageStore:
    """把图片字节落盘到 <root>/<subdir>/<md5><suffix>。"""

    def __init__(self, root: Path, subdir: str = "images") -> None:
        self.root = Path(root)
        self.subdir = subdir.strip("/")

    def save(self, image_bytes: bytes, suffix: str = ".png") -> StoredImage:
        """按内容 md5 存盘；同内容重复写入返回 is_new=False。

        用法：info = store.save(png_bytes)  # info.rel_path 形如 "images/<md5>.png"
        """
        if not suffix.startswith("."):
            suffix = "." + suffix
        # 用 md5 不用 sha256：这里只做内容去重、不做安全校验，md5 更快，图片量级下碰撞概率可忽略
        md5 = hashlib.md5(image_bytes).hexdigest()
        rel_path = f"{self.subdir}/{md5}{suffix}"
        target = self.root / rel_path
        # 已存在就直接返回、不重写：这就是幂等的全部实现，也是「重跑入库不翻倍」的原因
        if target.exists():
            return StoredImage(rel_path=rel_path, md5=md5, is_new=False)

        target.parent.mkdir(parents=True, exist_ok=True)
        # tmp 名带 pid：多进程入库时同 md5 会写同名 tmp，互相踩会导致 rename 到半截文件
        tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
        tmp.write_bytes(image_bytes)
        # os.replace 是原子替换：别人要么读到旧文件、要么读到新文件，不会读到写了一半的图
        os.replace(tmp, target)  # 原子替换：rename 在同一文件系统上是原子的
        return StoredImage(rel_path=rel_path, md5=md5, is_new=True)
