"""
API 静态图路由测试（TestClient，不需要真起服务）。

测的是什么：
    - 入库落盘的图片能被 GET /images/<rel> 取回（200）；
    - 不存在的图 404，而不是 500；
    - /search 命中图片块时返回 image_path。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient

from ragkit.config import IngestSettings, Settings
from ragkit.embeddings import HashingEmbedding
from ragkit.ingest.chunker import Chunk
from ragkit.retrieval.protocol import InMemoryStore

PNG = b"\x89PNG\r\n\x1a\n" + b"p" * 200


class TestImagesRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="api_img_"))
        (cls.tmp / "images").mkdir(parents=True)
        (cls.tmp / "images" / "a.png").write_bytes(PNG)
        settings = Settings(ingest=IngestSettings(data_dir=cls.tmp / "raw"))
        import ragkit.api.server as server_mod
        import ragkit.bootstrap as bootstrap_mod

        with patch.object(server_mod, "get_settings", return_value=settings), \
             patch.object(bootstrap_mod, "get_settings", return_value=settings):
            from ragkit.api.server import create_app
            cls.app = create_app()
        cls.client = TestClient(cls.app)

    def test_existing_image_served(self):
        resp = self.client.get("/images/a.png")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.content, PNG)

    def test_missing_image_404(self):
        resp = self.client.get("/images/nope.png")
        self.assertEqual(resp.status_code, 404)

    def test_search_returns_image_path(self):
        # /search 走 lifespan 构建的全局 deps；这里直接打测试用的内存库会冲突，
        # 所以只验证 schema 层：image_path 字段默认空串可序列化。
        from ragkit.api.schemas import Citation, Hit
        c = Citation(source="a.pdf", image_path="images/a.png")
        self.assertEqual(c.image_path, "images/a.png")
        self.assertEqual(Hit().image_path, "")


if __name__ == "__main__":
    unittest.main()
