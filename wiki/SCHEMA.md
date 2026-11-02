# Wiki Schema

## 域
本项目的产品/技术知识库（由 RAG 语料编译）。

## 约定
- 文件名 = 标题 slug（中文保留，空白转 `-`）
- 每页带 frontmatter：title/slug/type/created/updated/confidence/contested/volatile/tags/sources
- 每页至少 2 条 `[[wikilink]]`，不允许孤儿页
- 新增页面必须同步 index.md；每次改动追加 log.md
- 机器产出先进 `drafts/`，人工校订后才进 `concepts/`

## 质量信号
- `confidence: low` → 禁止直答（会被路由的第二道门拦下）
- `contested: true` → 有未解冲突，退回检索
- `volatile: true` + 超过 90 天未更新 → 过期，退回检索
