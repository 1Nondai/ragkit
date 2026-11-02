# 04 · 编排层：LangGraph 怎么把"检索—判定—改写—生成"串起来

> 对应代码：`src/ragkit/graph/{state,prompts,router,nodes,graph}.py`
> 这一层决定系统的**行为**：什么时候检索、查不到怎么办、答案有没有依据。

---

## 1. 图长什么样

```mermaid
flowchart TB
    S([开始]) --> R[route 路由]
    R -->|chitchat| CC[chitchat 直答] --> E([结束])
    R -->|clarify| CL[clarify 追问] --> E
    R -->|kb| RW[rewrite 查询改写]
    RW --> RT[retrieve 多查询检索]
    RT --> GR[grade 相关性判定]
    GR -->|覆盖率不足 且 未到上限| RW
    GR -->|够用 / 已达上限| GN[generate 生成]
    GN --> VF[verify 幻觉校验]
    VF -->|不通过 且 有余量| GN
    VF --> E
```

几个必须记住的点：

- **两个循环都有上限**：`max_rewrite=2`（改写）、`max_generate_retry=1`（重生成）；
- **循环上限到了也必须走 generate**：生成节点会给出"未检索到"的兜底答复，而不是死循环；
- **闲聊/追问直接短路**：不进检索，省延迟、省 token。

---

## 2. 状态设计 state.py

用 `TypedDict`（`total=False`）而不是 pydantic：LangGraph 对它支持最成熟，且没有校验开销
（校验放在 API 边界做）。

```python
class RAGState(TypedDict, total=False):
    question: str
    session_id: str
    kb_name: Optional[str]        # 显式指定 → 会变成检索过滤条件
    route_kb: Optional[str]       # 路由判定 → 仅观测，不过滤
    rewritten_queries: List[str]
    effective_query: str
    rewrite_count: int
    hits / context / citations / retrieval_elapsed_ms
    answer / grounded / confidence
    timings: Dict[str, float]     # 每节点耗时
    trace: List[str]              # 执行轨迹
    errors / warnings
```

**为什么把 `timings` 和 `trace` 内建进状态**而不是只打日志：
排查时不用去翻日志猜，一次请求的输出里就带着"走了哪些节点、哪一步慢"。

> ⚠️ **踩过的坑（值得记）**：`StateGraph(dict)` 会把节点返回值当成**整个 state 覆盖**，
> 前一个节点写的字段会被后一个节点抹掉（症状：`question` 丢了、检索永远 0 命中）。
> 必须用 `StateGraph(RAGState)` 这个 TypedDict。这条写在 `graph.py` 的注释里了。

---

## 3. 路由 router.py：规则优先，LLM 兜底

```text
规则命中（零延迟、零成本、可解释） → 直接返回
规则没命中 → LLM 分类（只输出 kb / chitchat / clarify）
LLM 异常  → 安全降级为 kb（宁可多查一次，也不要拒答）
```

三类规则：

| 规则 | 例子 | 结果 |
| --- | --- | --- |
| `CHITCHAT_PATTERNS` | "你好"、"谢谢"、"你是谁" | `chitchat` |
| `CLARIFY_PATTERNS` | "这个是怎么办？" | `clarify` |
| `DEFAULT_KB_RULES` | 含"报错/故障"→ trouble；含"安装/部署"→ ops；含"规格/型号"→ product | `kb` + kb 标签 |

**为什么规则优先**：高频、明确的模式不该付模型费用，也不该承担模型抖动的风险。

**为什么路由自动判定的 kb 不过滤**（`nodes.py::node_route` 的注释）：
如果路由自动把 `kb` 塞进过滤条件，而存量数据没有 `kb` 标签，结果会被**全部过滤掉**。
所以自动结果只写进 `route_kb` 供观测；只有调用方显式传 `kb_name` 才过滤。

---

## 4. 查询改写 rewrite：为什么要改写

用户问句往往口语化、带指代词、缺关键词。改写把它变成 3 个**互补**的查询：

1. 偏原文（保留专有名词/型号/错误码）；
2. 偏同义扩展；
3. 偏关键词提取。

三条保护措施：

- **原问题始终排在第一个**（`if question not in candidates: insert(0, ...)`），
  防止模型改写跑偏导致"改写了反而查不到"；
- 离线或重试场景用规则扩展 `_rule_expand`（按标点切分 + 抽取英文/数字词），不依赖模型；
- 改写次数记在 `rewrite_count`，给循环兜底。

`prompts.py::REWRITE_SYSTEM` 明确要求"不要臆造原问题里没有的实体"——
否则改写会引入幻觉实体，召回一堆无关内容。

---

## 5. 检索节点 retrieve：多查询 + 投票

```python
for q in queries:                      # 3 个查询各检索一次
    ctx = deps.service.search(q, filters=_filters(state))
    for hit in ctx.hits:
        if hit.chunk_id in seen:
            seen[hit.chunk_id]["score"] += hit.score    # 多查询投票，累加
```

同一片段被多个查询命中 → 分数累加。这是"多查询召回"提升召回率的直接体现，
代价是检索次数 ×N（成本翻倍，所以 N 默认 3，且被 `max_rewrite` 间接约束）。

节点最后拼好 `context`（带 `[n] 来源:` 编号），供生成节点与引用使用。

---

## 6. 判定节点 grade：够不够用？

两条判定路径：

| 模式 | 判定方式 |
| --- | --- |
| 在线（有模型） | 取 top-3 让模型判 yes/no，命中比例 ≥ `min_grounded_score` 视为够用 |
| 离线 / 未启用判定 | 关键词覆盖率：`问题内容词` 在 top-3 文本合集里出现的比例 |

离线判定 `_keyword_grounding` 的设计：

- 抽取"内容词"= 英文/数字词（去停用词）+ **非虚词**构成的中文双字片段
  （虚词表：`_STOP_CHARS = 的是了么呢吗我你他它这那…`）；
- 取 **top-3 文本的合集**而不是单条最高——一个问题往往横跨多段文档；
- 问句全是虚词（没有内容词）→ 返回 0（无法判断依据性，按"没依据"处理）。

判定不通过 → 回 `rewrite` 重试；**次数用尽后仍然走 generate**（生成节点会老实说"未检索到"）。

> 阈值 `min_grounded_score` 默认 0.3：太高会频繁重试（延迟与成本上升），
> 太低会放弃检索直接生成（幻觉上升）。它是个**业务旋钮**，需要拿评测集调，见 `docs/06`。

---

## 7. 生成 + 校验

生成：

- 没有 context → 直接返回"未在知识库中检索到相关内容"，**不硬编**；
- 有 context → `ANSWER_SYSTEM` 里五条硬规则（只用上下文、带 `[n]` 引用、没有就说没有、中文、不复述问题）。

校验 `verify`：

- 在线：让模型输出 JSON `{"grounded": bool, "reason": str}`，解析失败视为通过（不能因为校验器抽风就拒答）；
- 离线：`grounded = bool(context.strip())`；
- 不通过且 `generate_retry < max_generate_retry` → 重新生成一次。

---

## 8. 两种执行器：LangGraph 与 SimpleRunner

```python
def build_graph(deps):
    try:
        from langgraph.graph import StateGraph
    except Exception:
        return SimpleRunner(deps)      # 无 langgraph 也能跑完整流程
    ...
```

`SimpleRunner` 用纯 Python 复现同样的控制流。它的价值：langgraph 是重依赖，
精简环境/CI 里可能没装；有它就能保证"至少能跑通"。

**为什么敢这么写**：节点是纯函数（`node_xxx(state, deps) -> dict`），
不依赖任何框架对象，换执行器只是换"谁来调这些函数"。

---

## 9. 依赖注入 Deps：所有节点共享一份

```python
@dataclass
class Deps:
    service: RetrievalService
    chat: ChatModel
    router: Optional[HybridRouter]
    settings: Settings
    history: Optional[HistoryStore]
    use_llm_judge: bool = True
```

好处：

- 测试里注入内存实现（见 `tests/test_graph_flow.py`）；
- 脚本 / API / 测试共用同一份装配（`bootstrap.build_deps()`），
  保证"命令行跑的和接口跑的是同一条链路"。

`HistoryStore` 目前是**进程内字典**（`max_turns=10`），重启即失。
生产应换成 Redis 或 PG——这是已知限制，写在 `docs/07`。

---

## 10. 一次请求的完整输出长什么样

```bash
python scripts/query.py "启动报 illegal instruction 怎么办" --json
```

```json
{
  "route": "kb",
  "trace": ["route", "rewrite", "retrieve", "grade", "generate", "verify"],
  "timings": {"route": 0.6, "rewrite": 0.1, "retrieve": 11.6, "grade": 0.02, "generate": 1.3, "verify": 0.0},
  "hits": [{"source": "operational_faq.md", "title": "...", "score": 0.0938}],
  "answer": "...",
  "grounded": true
}
```

**排障顺序**：先看 `trace`（有没有重试）→ 再看 `hits`（捞回来什么）→ 再看 `timings`（慢在哪）。

---

## 11. 这一层的面试考点

| 问题 | 回答要点 |
| --- | --- |
| 为什么要路由？ | 闲聊不该检索；多知识库要隔离；省延迟和成本 |
| 规则 vs LLM 路由？ | 规则优先（可解释零成本），LLM 兜底长尾，异常降级到 kb |
| 为什么要改写？ | 口语化/指代词/缺关键词；但要保留原问题兜底 |
| 循环为什么必须有上限？ | 自我纠正天然是循环图，没上限就是成本与延迟的出血点 |
| 判定不通过怎么办？ | 改写重试；次数用尽仍生成，但生成节点会如实说"没检索到" |
| 幻觉怎么控制？ | 提示词硬约束 + 上下文带引用编号 + 生成后校验 + 校验失败只能重试 N 次 |
| 为什么节点要纯函数？ | 可注入依赖、可单测、换执行器不改业务 |
| StateGraph 传 dict 会怎样？ | state 被整体覆盖，字段丢失（本项目踩过） |
| 历史存哪？ | 现在进程内字典；生产换 Redis/PG（已知限制） |
