# 课程版（v0）代码存档

这个目录里是**最初的课程作业版本**，原样保留，不作维护。

它保留的价值：
1. 能看出"从学习版到工程版"的演进过程（面试时这是加分项，前提是你讲得出为什么改）；
2. 课程版的思路（LangGraph 节点、Grader chain、web search 兜底）仍然可读。

## 目录说明

| 目录/文件 | 原来做什么 |
| --- | --- |
| `agent/` | 早期的 RAG agent 封装 |
| `graph/` | 第一版 LangGraph 图：rewrite → retrieve → generate |
| `graph2/` | 第二版：加了文档评分、幻觉判定、路由、联网兜底 + Gradio demo |
| `llm_models/` | LLM 与 embedding 的直连初始化（配置散落在代码里） |
| `tools/` | retriever tool |
| `utils/` | 环境变量、日志、打印工具 |
| `datas/` | 原始语料（Markdown 与切片产物 JSON） |
| `documents/` | 文档解析相关 |
| `test_milvus/`、`test_vector/` 等 | 各种一次性验证脚本 |
| `requirements-course.txt` | 当时的依赖快照 |

## v0 → v1 主要变化（详见 docs/08）

| 维度 | 课程版 v0 | 企业版 v1（`src/ragkit`） |
| --- | --- | --- |
| 配置 | 模块级常量、地址写死 | pydantic-settings + `.env`，密钥可脱敏 |
| 加载 | 依赖 `unstructured`（重、易碎） | 标准库解析 Markdown，接口可换 |
| 切片 | 按元素合并，字段依赖解析器版本 | 结构切分 + 递归切分 + 重叠，chunk_id 幂等 |
| 检索 | 单一稠密向量 | 稠密 + BM25 双路 + RRF 融合 + 可选重排 |
| 编排 | 单条链路，失败即止 | 路由 + 改写重试 + 幻觉校验，全部带上限与降级 |
| 评测 | 无 | 12 条评测集 + recall/hit/MRR/覆盖率/延迟 |
| 服务 | Gradio demo | FastAPI（/chat /search /admin/ingest /health）+ OpenAPI |
| 测试 | 无 | 46 条单测，裸环境可跑 |
