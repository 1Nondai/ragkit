# ragkit · 企业级 RAG 工程骨架

**混合检索（稠密 + BM25）+ RRF 融合 + LangGraph 自我纠正编排 + 可量化评测。**

这不是一个"跑通 demo 就结束"的作业，而是一个**能跑、能测、能讲清楚取舍**的工程骨架：
一条命令入库、一条命令问答、一条命令评测、一条命令起服务。

> 语料示例：Milvus 官方文档 + 两篇中文半导体技术报告（7 个文件 → 95 段落 → 102 chunk）。

---

## 1. 30 秒看完

```bash
# ① 装依赖（离线最小集：只需 pydantic + pydantic-settings）
pip install -e .

# ② 一条命令跑通整条链路（不需要 Milvus、不需要任何 Key）
python scripts/demo.py

# ③ 跑评测，看真实数字
python scripts/eval.py --memory
```

```text
recall 0.354 | hit_rate 0.50 | mrr 0.417 | latency p50 3.9ms
```

⚠️ 这个召回率**难看是应该的**：离线档用的是 `HashingEmbedding`（词袋哈希，**没有语义能力**），
它验证的是"管道通不通"，不是"效果好不好"。换成真实 embedding 后应显著上升，
届时的数字才是系统能力。**不要用离线档的指标对外讲效果**，这一点在 `docs/07` 里写死了。

想要真实效果：

```bash
pip install -e ".[runtime,dev]"
docker compose up -d                       # Milvus Standalone + etcd + minio
cp .env.example .env                       # 填 RAG_EMBEDDING__API_KEY / RAG_LLM__API_KEY
python scripts/ingest.py --recreate        # 换 embedding 必须重建
python scripts/query.py "Milvus 支持哪些索引类型"
python scripts/serve.py                    # http://127.0.0.1:8099/docs
```

---

## 2. 流水线

```text
问题 → 路由（该不该检索）→ 查询改写（3 个互补查询）→ 双路召回（稠密 + BM25）
     → RRF 融合 → 相关性判定 →（不足则改写重试，有上限）→ 生成（带引用）→ 幻觉校验 → 返回
```

| 层 | 目录 | 关键抽象 | 可替换实现 |
| --- | --- | --- | --- |
| 配置 | `config.py` | `Settings`（env 前缀 `RAG_`） | `.env` / 环境变量 |
| 向量化 | `embeddings.py` | `Embeddings` | `HashingEmbedding` / `OpenAICompatEmbedding` |
| 数据 | `ingest/` | `Section` / `Chunk` / `IngestPipeline` | 换 loader 接 PDF/HTML |
| 检索 | `retrieval/` | `VectorStore` | `InMemoryStore` / `MilvusStore` |
| 编排 | `graph/` | `RAGState` + 节点纯函数 | LangGraph / `SimpleRunner` |
| 模型 | `llm.py` | `ChatModel` | `OpenAICompatChat` / `ExtractiveLLM` |
| 服务 | `api/` | pydantic schema + FastAPI | — |
| 评测 | `eval/` | `EvalCase` / `EvalReport` | — |

---

## 3. 三档运行模式

| 模式 | 向量库 | Embedding | 生成 | 能做什么 | 不能做什么 |
| --- | --- | --- | --- | --- | --- |
| **离线演示** | 内存库 | 哈希 | 抽句式兜底 | 一条命令跑通、跑 CI、跑单测 | ❌ 不能评估检索质量 |
| **本地真实** | Docker Milvus | OpenAI 兼容接口 | DeepSeek 等 | 真实混合检索 + BM25 + 生成 | 需网络与 Key |
| **生产** | Milvus 集群 | 同上 | 同上 | 加鉴权、网关、Redis 历史 | 需补权限/限流（见 `docs/07`） |

为什么要有离线档：面试/分享最怕现场跑不起来，CI 也不能依赖外部服务。
代价是必须诚实标注它的能力边界。

---

## 3.5 多模态（PDF / 图片）

ragkit 原生支持 PDF 与图片检索，全部可降级（没有 GPU、没有 Key 也能跑通流程）：

| 环节 | 能力 | 配置 |
| --- | --- | --- |
| PDF 解析 | 拆页 → OCR 三档：`none`（只抽文本层）/ `rapidocr`（本地 CPU）/ `dots`（dots.ocr 版面解析，需 GPU 服务） | `RAG_OCR__PROVIDER` |
| 图片块 | 版面里的图裁出落盘（md5 去重）→ VLM 生成中文描述（有缓存）→ 成为 `modality=image` 的块 | `RAG_CAPTION__*` |
| 图搜图 | 图片向量单独一路（`dense_img` 字段）；`POST /search-image` 给 base64 图返回相关图片块 | `RAG_EMBEDDING__PROVIDER=dashscope-mm` |
| 图文回答 | 命中图片块时把图塞给视觉模型（≤3 张、去重）；视觉调用失败自动降级纯文本 | 生成模型需支持视觉输入 |

真实数据验收（18 页 Flink PDF + dots.ocr 预解析结果）：42 个 section（8 个图片块）、
8 张图真实裁出落盘、坏页（模型输出烂 JSON）自动跳过并回落文本层、图搜图管道闭环。

**诚实边界**：离线档（哈希 embedding）只能验证流程，中文语义命中质量差；
`dashscope-mm` 调用形状按官方文档实现但未接真实 Key 验证过——接入后第一件事是用
`data/eval/eval_set_multimodal.jsonl` 跑一遍 `ragkit-eval`（含 `image_gold` 图片命中率指标）。

---

## 4. 命令行

| 命令 | 作用 |
| --- | --- |
| `python scripts/demo.py` | 离线一键演示：入库 → 检索 → 生成 |
| `python scripts/ingest.py --recreate` | 入库（`--kb product` 打知识库标签） |
| `python scripts/query.py "问题" --json` | 单次问答（`--json` 打印 trace/timings/hits，排障首选） |
| `python scripts/eval.py --memory` | 跑评测，产出 `reports/eval_report.{md,json}` |
| `python scripts/eval_offline.py --top-k 20 --a-b` | 离线调参专用：改 top_k / 切片，并做逐题 diff |
| `python scripts/serve.py` | 起 HTTP 服务（`/docs` 是 Swagger） |
| `python scripts/build_wiki.py --lint` | 把语料编译成 wiki（可选增强层） |
| `python scripts/wiki_stats.py` | 量 wiki 层命中率与四条质量口径 |

`pip install -e .` 后还可用 `ragkit-ingest` / `ragkit-query` / `ragkit-eval`。

---

## 5. 五个值得讲的设计点

1. **双路召回 + RRF 融合**：稠密扛"换个说法"，BM25 扛"型号/错误码"；按排名融合，免疫量纲差异。
2. **幂等入库**：`chunk_id = sha1(文件名|标题|正文)`，重复导入不翻倍；换模型用 `--recreate` 重建。
3. **循环必须有上限**：改写重试 `max_rewrite=2`、重生成 `max_generate_retry=1`，没有上限就是成本出血点。
4. **处处降级**：路由失败→进知识库；重排失败→退回融合分；模型失败→离线抽取；Milvus 连不上→回落内存库。
5. **可测量的评测**：12 条用例 + recall/hit/MRR/覆盖率/延迟，调参前后逐题 diff。

---

## 6. 文档（从 0 到 1 的讲义）

| 文档 | 内容 |
| --- | --- |
| `docs/00-总览与架构.md` | 全貌 + **十张竖排分层细化图 + 一张综合图**；每张图下按箭头讲"上一步交出什么、下一步为什么接得住" |
| `docs/01-从0到1环境搭建.md` | 空机器到全链路跑通，含排障表 |
| `docs/02-数据层-加载切片入库.md` | 加载、切片三条经验、幂等、换模型为什么重建 |
| `docs/03-检索层-混合检索与融合重排.md` | HNSW + BM25 + RRF + 三档重排 |
| `docs/04-编排层-LangGraph与自我纠正.md` | 状态设计、路由、改写、判定、校验、两种执行器 |
| `docs/05-服务层与部署.md` | 接口契约、鉴权、容器化、上线前检查清单 |
| `docs/06-评测与调优实战.md` | 指标口径、调参实验、逐题 diff |
| `docs/07-面试问答口径与已知限制.md` | 能讲什么、不能吹什么、被追问怎么答 |
| `docs/08-从课程版到企业版的改造清单.md` | v0→v1 演进与"故意没做的事" |
| `docs/09-全流程逐步骤讲解.md` | **一次请求的逐帧拆解**（函数、输入输出、真实耗时、失败路径） |
| `docs/10-知识库增强-LLM-Wiki层.md` | wiki 层值不值、五道质量门、阈值扫描与实测 |
| `docs/11-代码分模块讲解.md` | **按目录树 16 章**：每个目录干什么、每个文件/函数的作用与用法（带真实签名） |
| `docs/12-根目录三个配置文件详解.md` | pyproject / docker-compose / Dockerfile：三种格式语法 → 逐段讲 → 常见坑 → 面试口径 |
| `docs/13-Langfuse观测层教学.md` | **可选观测层**：三层 span（请求/节点/模型调用）→ 分数与 session → Noop 降级 → dataset 实验；含 v1~v5 版本阶梯与实测输出 |
| `docs/执行流程图.jpg` | 一次问答的完整执行路径（标签是真实函数名）：两路召回 → RRF → 重排 → 两个带上限的回环 → 五条降级 |

---

## 7. 已知限制（先说清楚）

- 离线哈希向量**没有语义能力**，只能验证管道；
- `ApiReranker` 是**接口骨架**（HTTP 调用与降级已就位），未接真实 cross-encoder 服务；
- 多轮历史是**进程内字典**，重启即失，生产应换 Redis/PG；
- 路由以**关键词规则**为主，LLM 只兜底长尾；
- 无租户/权限模型，单知识库逻辑；
- 评测是**词面关键词口径**，刻意不用 LLM-as-judge（不可复现）；
- BM25 Function 需要 Milvus **Standalone/集群**，Milvus Lite 不支持；
- Wiki 层（可选，默认关）是**词法匹配**，对"英文语料 + 中文提问"几乎失效（实测命中率 41.7%、覆盖率 71.7%，见 `docs/10`）。
- Langfuse 观测层（可选，默认关）是**开发期诊断工具**，不是主链路依赖：自托管六容器需 2~3 GB 内存，小机器建议接 Cloud；`user_id` 目前恒为 anonymous，`sample_rate` 已配置但未真正采样（见 `docs/13`）。

---

## 8. 质量状态

```bash
python -m unittest discover -s tests -t .     # 68 条单测，裸环境可跑
ruff check .                                  # 静态检查
python -m compileall -q src scripts           # 编译检查
```

CI（`.github/workflows/ci.yml`）在 Python 3.10/3.11/3.12 上跑：
静态检查 → 编译 → 单测 → 离线冒烟（demo + eval）。全部不依赖网络与外部服务。

---

## 9. 目录

```text
src/ragkit/     主包（config / embeddings / llm / ingest / retrieval / graph / eval / api / cli / bootstrap）
scripts/        demo / ingest / query / eval / serve
tests/          15 个测试文件 / 132 条用例
data/raw/       示例语料（7 个 md）
data/eval/      评测集（12 条 JSONL + 3 条多模态）
docs/           00~12 讲义
```

License: MIT
