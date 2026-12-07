# 1\. **先搞清楚 Langfuse 到底是什么**

## 1.1. **一句话**

Langfuse 是给大模型应用用的"行车记录仪"：你每一次问答经过哪些步骤、每步花多久、调了几次模型、烧了多少 token、最后答案好不好，它都给你结构化存下来，然后在网页 UI 里摊开给你看。

## 1.2. **它回答三个问题**

**1) 这一次请求到底走了哪条路？**
你的 RAG 有路由、wiki 短路、检索、重排、生成、校验……出了问题，日志是散的。Langfuse 把一次请求画成一棵树：根节点是"这次问答"，下面挂着每个步骤，最底下挂着每次模型调用。

**2) 哪一步慢、哪一步错？**
每个节点都有耗时和状态。是检索慢还是生成慢，是模型超时还是解析报错，一眼能看出来。

**3) 质量能不能量化？**
它支持给每次请求"打分数"：confidence 多少、有没有幻觉、wiki 命没命中。分数能筛、能画曲线，还能跟评测数据集绑在一起做跨轮对比。

## 1.3. **六个核心概念（一张表）**

| 概念 | 是什么 | 在哪见到 |
|---|---|---|
| Project | 一个应用，对应一对 key | 建项目时拿到 public key / secret key |
| Trace | **一次请求**的整棵树 | UI 的 Traces 列表 |
| Observation | 树上的一个节点，分 span / generation / chain 等类型 | trace 详情里 |
| Score | 挂在 trace（或某个节点）上的分数 | trace 详情右侧 |
| Session | 把多轮对话串起来（同一个会话 id） | Sessions 页 |
| Dataset / Experiment | 评测用例集 + 一次跑分结果 | Datasets / Experiments 页 |

## 1.4. **数据是怎么走到 UI 的**

```
你的代码
  │  SDK（OpenTelemetry）异步批量上报
  ▼
Langfuse ingestion API（web 容器，:3000）
  │  进 redis 队列
  ▼
worker 容器 → 写 clickhouse（trace 明细）+ postgres（元数据）+ minio（大字段）
  ▼
web UI ← 你打开 http://127.0.0.1:3000 看到的页面
```

关键点：**上报是异步批量的**。代码里写完 span，数据是在后台攒一批才发；进程要退出、或者你想立刻在 UI 里看到，就得手动 `flush()`。这是新手最常踩的坑——代码没报错，UI 里啥也没有，因为还在队列里。

---

# 2\. **v1：发一条 trace（最小可跑）**

## 2.1. **这一步加什么**

先不接业务，就把"一次调用"这个动作记下来，让你在 UI 里看见第一棵树。这一步跑通，后面所有东西都是在这个骨架上加枝节。

## 2.2. **服务端先起来**

两条路，选一条：

**路线 A：Langfuse Cloud（最快）**
去 cloud.langfuse.com 注册 → 建项目 → 拿 `pk-lf-...` / `sk-lf-...`。注意这台机器上实测过：Cloud **直连可达，走本地 Clash 代理反而不通**（curl 返回 000），所以别给 Python 配代理。

**路线 B：自托管（项目用的这条）**
项目里有 `docker-compose.langfuse.yml`：

```bash
docker compose -f docker-compose.langfuse.yml up -d
# 等 1~2 分钟，浏览器打开 http://127.0.0.1:3000
# 注册账号 → 建项目 → 复制 public/secret key
```

## 2.3. **最小代码**

装包（项目里是可选依赖）：

```bash
pip install "langfuse>=5,<6"
```

```python
# ===== 第 1 步：建客户端（一个进程建一次，别每次请求都建）=====
from langfuse import Langfuse

client = Langfuse(
    public_key="pk-lf-xxxx",        # 项目公钥：建项目时拿到
    secret_key="sk-lf-xxxx",        # 项目私钥：只放服务端，别进前端、别提交仓库
    host="http://127.0.0.1:3000",   # 数据发到哪：自托管=本机 3000；Cloud=https://cloud.langfuse.com
)

# ===== 第 2 步：开根节点，把这次请求包起来 =====
# with 块里开的任何节点都会自动挂到它下面，不用手动传 parent
with client.start_as_current_observation(
    name="hello",                 # UI 里显示的节点名
    as_type="span",               # 通用步骤；模型调用要用 generation 才统计 token
    input={"question": "你好"},   # 输入原样存下来，方便回放
) as obs:
    # ===== 第 3 步：业务代码放这里 =====
    answer = "你好，我是知识库助手。"
    obs.update(output={"answer": answer})   # 补输出，UI 里"进什么、出什么"能对上

# ===== 第 4 步：立刻上报（不 flush，数据还在内存队列里，UI 看不到）=====
client.flush()
print(answer)
```

逐行说人话：

- `Langfuse(...)`：连上服务端。`host` 决定数据发到哪，自托管就是本机 3000。
- `start_as_current_observation(...)`：开一个节点并把它设为"当前上下文"。`with` 块里的任何节点都会自动挂到它下面——这就是父子关系的来源，不需要你手动传 parent。
- `as_type="span"`：节点类型，span 是通用步骤。
- `obs.update(output=...)`：补上这次调用的结果。
- `flush()`：把队列里的数据立刻发出去。

## 2.4. **离线自测版（不联网也能验证接线）**

没有服务端、没有 key 的时候，用自定义 exporter 把 span 截获下来——能抓到 span 就说明接线是通的。这段是本机实测跑过的：

```python
# ===== 第 1 步：准备一个"截获器"，把 SDK 要发出去的 span 收下来 =====
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from langfuse import Langfuse

captured = []   # 收 span 的篮子


class Capture(SpanExporter):
    """把 SDK 要发出去的 span 截下来，存进列表。"""

    def export(self, spans):
        captured.extend(spans)            # SDK 调这里 = 有数据要发，我们收下
        return SpanExportResult.SUCCESS   # 回"发送成功"，否则 SDK 会重试

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=30000):
        return True                       # 允许立即冲刷


# ===== 第 2 步：建客户端，把上报出口换成上面的截获器 =====
client = Langfuse(
    public_key="pk-lf-xxxx",     # 随便写，但每次探测要换新 key（SDK 按 key 做单例）
    secret_key="sk-lf-xxxx",
    host="http://127.0.0.1:1",   # 故意打不通：只验证 span 生成，不验证上报
    tracing_enabled=True,
    span_exporter=Capture(),     # ← 关键：数据不发网络，发给 captured
)

# ===== 第 3 步：跑一段嵌套调用，制造三层 span =====
with client.start_as_current_observation(name="rag-query", as_type="span") as root:
    with client.start_as_current_observation(name="route", as_type="chain"):
        pass
    with client.start_as_current_observation(
        name="llm.invoke", as_type="generation", model="deepseek-chat"
    ) as gen:
        gen.update(output="模型回答")

# ===== 第 4 步：先 flush 再断言（不 flush，captured 一定是空的）=====
client.flush()

for s in captured:
    print(s.name, (s.attributes or {}).get("langfuse.observation.type"))
```

两个必须知道的细节：

1. **public_key 不能复用**。SDK 内部按 public_key 做单例，同一个 key 第二次构造会拿到旧实例，你新传的 `span_exporter` 被静默忽略——看起来就像"抓不到 span"。
2. **断言前必须 flush**。span 先躺在队列里，不 flush 列表就是空的，看着像接线坏了，其实没坏。

## 2.5. **实测输出**

用上面的代码在本机（langfuse 5.2.0）跑出来：

```
API error: Failed to send 2 scores to Langfuse. ... [WinError 10061] 目标计算机积极拒绝
=== 捕获到的 span ===
route          type=chain      parent=rag-query
llm.invoke     type=generation parent=retrieve
retrieve       type=chain      parent=rag-query
rag-query      type=span       parent=-
```

那行 `API error` 是故意的：host 指向了一个不存在的端口，上报失败。注意它只是打了一行字——**上报失败不会抛异常打断你的程序**，这是 Langfuse 的设计，也是你后面做"旁路"的基础。

## 2.6. **UI 里看到什么**

打开 Langfuse → Traces，能看到一条 `hello`（或 `rag-query`）的记录；点进去是树状图，每个节点有名字、类型、耗时、输入输出。Sessions 页能按会话聚合，Scores 页能按分数筛。

## 2.7. **这一版还缺什么**

只有一条扁平记录，看不出层次；没有分数；没有身份（谁问的、哪个会话）。下一版把"树"长出来。

---

# 3\. **v2：三层 span，让一次请求变成一棵树**

## 3.1. **observation 的七种类型**

`as_type` 能填的值（v5 实测签名里列出来的）：

| 类型 | 什么时候用 | 例子 |
|---|---|---|
| `span` | 通用步骤 | 整次请求的根节点 |
| `chain` | 链式/节点式处理 | 图里的一个节点（route / retrieve） |
| `generation` | 一次模型调用 | llm.invoke，带 model 和 token 用量 |
| `retriever` | 检索动作 | Milvus 查询 |
| `tool` | 工具调用 | Agent 调函数 |
| `agent` | 一个 agent 回合 | 多步推理 |
| `embedding` / `evaluator` / `guardrail` | 向量化 / 打分器 / 护栏 | 按需 |

项目里用三种：根节点 `span`、节点 `chain`、模型调用 `generation`。**generation 是唯一会自动统计 token 和成本的类型**，所以模型调用一定要标成 generation，别用 span 糊弄。

## 3.2. **嵌套装法（父子关系怎么来的）**

```python
with client.start_as_current_observation(name="rag-query", as_type="span") as root:   # 第 1 层：整次请求
    with client.start_as_current_observation(name="retrieve", as_type="chain"):       # 第 2 层：一个节点
        with client.start_as_current_observation(                                      # 第 3 层：节点里的模型调用
            name="llm.invoke", as_type="generation", model="deepseek-chat"
        ) as gen:
            gen.update(output="...")   # 补输出，UI 里能看到这次调用产出了什么
```

`with` 是"进入当前上下文"：嵌三层，就自然长出三层父子关系。底层是 OpenTelemetry 的上下文栈，SDK 在退出 `with` 时自动结束 span 并挂到父节点上。

## 3.3. **实测输出：树长这样**

上面这段在本机跑出来（自己写了个父子关系打印）：

```
route          type=chain      parent=rag-query
llm.invoke     type=generation parent=retrieve
retrieve       type=chain      parent=rag-query
rag-query      type=span       parent=-
```

翻译：`rag-query` 是根；`route`、`retrieve` 是它的孩子；`llm.invoke` 是 `retrieve` 的孩子。UI 里就是同构的缩进树。

## 3.4. **两种接法：手写 vs CallbackHandler**

**手写 observation（项目用的这条）**：自己控制哪里开节点，适合非 LangChain 的代码、或者想精确控制节点粒度的场景。上面全部示例都是这种。

**LangChain / LangGraph 回调（生态里的标准做法）**：给一次运行挂一个回调处理器，链里的每一步自动变节点，不用手写。

```python
# ===== 第 1 步：一次请求建一个 handler（不要全局单例，并发会串号）=====
from langfuse.langchain import CallbackHandler

handler = CallbackHandler(public_key="pk-lf-xxxx")

# ===== 第 2 步：挂到 callbacks，同时用 metadata 带身份 =====
chain.invoke(
    {"question": "什么是 Flink Checkpoint"},
    config={
        "callbacks": [handler],            # 链里每一步自动变节点
        "metadata": {
            "langfuse_user_id": "u-1001",        # 谁问的
            "langfuse_session_id": "s-20261116", # 哪个会话（多轮聚合靠它）
            "langfuse_trace_name": "rag-chat",   # UI 里的标题
        },
    },
)

# ===== 第 3 步：拿 trace_id，之后打反馈分数要用 =====
trace_id = handler.last_trace_id   # 32 位 hex
```

三个坑（都实测过）：

1. **handler 不能全局复用**。它身上的 `last_trace_id` 是实例状态，并发时会被最后完成的请求覆盖，反馈分数就打到了别人的 trace 上。一请求一个 handler，构造很便宜。
2. **用户/会话/名字走 `metadata`**，key 是 `langfuse_user_id` / `langfuse_session_id` / `langfuse_trace_name` / `langfuse_tags`，不是构造参数。
3. **LangGraph 节点里的模型调用不需要手动挂 config**，它会继承父上下文，自动挂到当前节点下。

## 3.5. **这一版还缺什么**

树有了，但看不出"这次答得好不好"——没有分数；也不知道是哪个用户、哪段会话。下一版补身份和分数。

---

# 4\. **v3：分数与身份（scores / session / user）**

## 4.1. **score 的三种数据类型**

| data_type | 含义 | 例子 |
|---|---|---|
| `NUMERIC` | 数值，能画曲线、算均值 | confidence 0.87 |
| `BOOLEAN` | 是/否 | grounded=true |
| `CATEGORICAL` | 分类 | 反馈："有用" / "没用" |

分数可以打在 trace 上，也可以打在单个 observation 上（比如"这个检索节点的命中率"）。

## 4.2. **session 与 user 怎么挂**

v5 里它们**不是构造参数**，是 trace 级属性，写到根 span 的 OTel 对象上。项目里的写法是：

```python
with client.start_as_current_observation(
    name="rag-query", as_type="span", input={"question": q}
) as root:                                     # 第 1 步：开根 span
    otel = getattr(root, "_otel_span", None)   # 第 2 步：拿底层 OTel 对象（拿不到就跳过）
    if otel is not None:
        otel.set_attribute("session.id", "s-20261116")        # 会话：多轮聚合成一条
        otel.set_attribute("user.id", "u-1001")               # 用户：能按人筛
        otel.set_attribute("langfuse.trace.tags", ["ragkit", "kb:ops"])  # 标签：按环境/知识库分组
```

为什么要兜一层 `try`：属性写失败不能影响业务，这是后面"旁路原则"的伏笔。

## 4.3. **代码 + 实测**

```python
with client.start_as_current_observation(name="rag-query", as_type="span") as root:
    # 第 1 步：给根节点补输出和摘要（摘要只放小字段，别塞全文）
    client.update_current_span(
        output={"answer": "..."},
        metadata={"grounded": True, "hits": 5},
    )
    # 第 2 步：打分数——数值型能画曲线，布尔型能筛
    client.score_current_trace(name="confidence", value=0.87, data_type="NUMERIC")
    client.score_current_trace(name="grounded", value=1.0, data_type="BOOLEAN")
```

实测里它会往服务端发 2 条 score；网络不通时打印：

```
API error: Failed to send 2 scores to Langfuse. Scores will be dropped. ...
```

注意"Scores will be dropped"——**分数走的是独立队列，丢了自己认**。所以：打完分数要 `flush()`；生产上最好在请求收尾统一 flush，别指望进程退出时一定来得及。

## 4.4. **这一版还缺什么**

功能齐了，但它现在**和主链路绑死了**：SDK 没装就 import 失败，key 没配就报错，网络断了拖慢请求。下一版把它做成旁路。

---

# 5\. **v4：做成旁路，不能拖垮业务**

## 5.1. **三条硬约束**

1. **默认关**：仓库 clone 下来不配任何 key，行为必须和没加这层时一模一样。
2. **SDK 不装也能跑**：`langfuse` 是可选依赖，`obs` 是 optional extra；CI 故意不装它，持续验证这条路径。
3. **上报失败不影响答案**：网络断、服务重启、属性写失败，最多打一行 debug 日志，问答照常返回。

## 5.2. **Protocol + Noop + 三级降级**

项目里的做法：定义一个接口（`TraceSink`），写两个实现——真实现和空实现；构造时按配置决定给哪个。

```python
class NoopSink:
    """空实现：什么都不记，只为让调用方不用写 if 判断。"""

    active = False        # ← 调用方只看这个字段：False 就直接跑业务，零开销

    @contextmanager
    def request_span(self, state):
        yield None        # 请求级：进/出什么都不做

    @contextmanager
    def node_span(self, name):
        yield None        # 节点级：同上

    @contextmanager
    def generation_span(self, *, name, input, model, metadata=None):
        yield None        # 模型级：同上

    def record_result(self, state):
        return None       # 收尾：不写分数

    def record_error(self, exc):
        return None       # 失败：不做标记

    def flush(self):
        return None       # 没有数据要推
```

`build_trace_sink()` 三级降级，按顺序检查：

| 顺序 | 条件 | 结果 |
|---|---|---|
| ① | `obs.enabled = False`（默认） | NoopSink，**SDK 一行都不 import** |
| ② | 启用了但缺 public/secret key | NoopSink + 一条警告 |
| ③ | SDK 没装 / 初始化失败 | NoopSink + 一条警告 |

## 5.3. **flush 与批量**

- 默认 SDK 会攒一批再发。请求量低的时候，UI 里可能延迟好几秒才出现数据。
- 想实时看，配 `flush_at=1` / `flush_interval=0.5`，或者请求收尾手动 `flush()`。
- 进程退出前必须 flush，否则最后一批会丢。
- 压测时反过来：把 `flush_on_finish` 关掉攒批，否则每请求一次 HTTP 反而拖慢。

## 5.4. **项目里的真实写法**

`src/ragkit/obs/` 三个文件，346 行：

| 文件 | 职责 |
|---|---|
| `protocol.py` | `TraceSink` 接口 + `NoopSink` |
| `langfuse_sink.py` | `LangfuseSink`（真实现）+ `ObservableChat`（包模型调用）+ `build_trace_sink`（降级构造） |
| `__init__.py` | 导出 |

三个集成点，全项目只有这三处知道观测存在：

| 集成点 | 位置 | 干什么 |
|---|---|---|
| 请求级 | `graph.run()` | 根 span `rag-query`，正常结束 `record_result`，异常 `record_error` 后原样抛出 |
| 节点级 | `graph.py` 的节点包装 + `SimpleRunner._step` | 每个图节点套一层 `chain` span；两个执行器都包，langgraph 缺失也不断 |
| 模型级 | `ObservableChat`（bootstrap 里包在 chat 外面） | 每次 `invoke` 记一条 generation，带模型名、输入、输出、耗时 |

两个容易忽略的细节：

1. **离线实现不包**：`Deps.offline` 是靠 `isinstance(chat, ExtractiveLLM)` 判断的，包一层会把这个判断弄坏，所以离线模式直接跳过包装。
2. **界面属性写失败只打 debug**：session/user/tags 是"锦上添花"，写不进去不能让请求挂。

## 5.5. **这一版还缺什么**

观测有了，但**评测还是本地跑完就覆盖**：改完参数再跑一轮，上一轮的 JSON 就没了，没法回答"这轮哪几题变好了"。下一版用 dataset + experiment 解决。

---

# 6\. **v5：dataset + experiment（评测闭环）**

## 6.1. **为什么本地 JSON 不够**

本地 eval 每跑一次覆盖一次报告，你只能看到"现在多少分"，看不到"相对上一轮哪变了"。调检索参数最怕这个——改了 k 从 5 到 10，recall 涨了 3 个点，但有三道题变差了，本地报告翻不出来。

Langfuse 的做法：把用例存成 dataset，每次跑分是一次 experiment，**同一个实验名下多轮结果并排**，逐题 diff。

## 6.2. **三件套**

| 件 | 是什么 | 项目里的对应 |
|---|---|---|
| Dataset | 一批评测用例（input + 期望输出 + 元数据） | `eval_set.jsonl` 的 40 条，六类标签 |
| Task | 拿一条用例跑一次完整链路 | 每题跑一次 `graph.run()` |
| Evaluator | 给跑分结果打分的小函数 | recall / hit_rate / mrr / answer_coverage |

## 6.3. **项目里的实现**

`src/ragkit/eval/langfuse_export.py` 两个函数：

- `export_dataset(client, cases)`：把 40 条用例写成 Langfuse dataset（`create_dataset` + 逐条 `create_dataset_item`）。
- `run_eval_experiment(deps, cases, run_name=...)`：用 `client.run_experiment(...)` 跑一轮，`task` 里每题调 `graph.run()`，`evaluators` 里用本地指标函数算四个分，自动挂到对应 trace 上。并发默认 4——全链路打真模型，拉满只会限流。

## 6.4. **命令**

```bash
# 只导数据集
python scripts/langfuse_eval.py --export-only

# 导数据集 + 跑一轮（实验名默认 ragkit-development）
python scripts/langfuse_eval.py

# 改完参数跑第二轮：同一个 run_name 才会并排对比
python scripts/langfuse_eval.py --run-only --run-name ragkit-v2
```

跑完会打印一个 UI 链接，点进去就是逐题对比表。

## 6.5. **这一版还缺什么**

- `user_id` 现在恒为 `anonymous`（`/chat` 没透传用户身份），按用户筛还做不到。
- `sample_rate` 配了但上游没用它丢请求，高 QPS 要真采样得在 `run()` 入口自己判。
- 评测导出直接摸 `sink._client` 私有属性，SDK 大版本升级可能断。

---

# 7\. **项目里是怎么搭的：从零复刻这层**

这一章不讲"为什么"，只讲"按什么顺序动手、每一步写哪个文件、写完怎么验"。**下面贴的代码是节选**（去掉了部分类型注解和长注释，逻辑不删），每段都能在对应文件里逐字对上；要全文就看文件。你在自己项目里想复刻这套观测层，照着 7.1 的表格从第 1 步走到第 8 步就行，每步都有验收命令。

## 7.1. **复刻顺序（一共八步，别跳）**

| 步 | 干什么 | 动哪个文件 | 验收方式 |
|---|---|---|---|
| 1 | 加可选依赖 | `pyproject.toml` | `pip install -e ".[obs]"` 后 `python -c "import langfuse"` 不报错 |
| 2 | 加配置块 | `config.py` | 设 `RAG_OBS__ENABLED=true`，`redacted()` 里能看到 `obs.enabled=True` |
| 3 | 定接口 + 空实现 | `obs/protocol.py` | 业务代码 import 这个接口，不 import langfuse |
| 4 | 写真实现 | `obs/langfuse_sink.py` | 本地起服务后能看见一条 trace |
| 5 | 接三个集成点 | `bootstrap.py` / `graph.py` / `nodes.py` | 跑一次问答，UI 里出节点树 |
| 6 | 补测试 | `tests/test_obs.py` | 不装 langfuse 也全绿 |
| 7 | 接评测 | `eval/langfuse_export.py` / `scripts/langfuse_eval.py` | 能导出 dataset、跑出实验链接 |
| 8 | 部署 | `docker-compose.langfuse.yml` / `.env.example` | UI 能打开、`.env` 有配置样例 |

顺序不能乱的两个理由：**先接口后实现**，业务层永远不依赖具体 SDK，换 Datadog/自研都只改一个文件；**先空实现后真实现**，从第 3 步开始主链路就始终可跑，后面每一步都是加法，不存在"改到一半项目起不来"。

## 7.2. **第一步：依赖怎么加**

`pyproject.toml` 里加一个 optional extra，不塞进主依赖：

```toml
# LLM 观测（Langfuse）。可选依赖：obs.enabled=false 或未安装时观测自动降级为无操作，
# CI 故意不装它——用来持续验证"SDK 缺失也不影响主链路"这条降级路径。
obs = [
    "langfuse>=5,<6",
]
```

装法：`pip install -e ".[obs]"`。

为什么必须做成可选：主依赖里塞 langfuse，等于让所有 clone 项目的人都得装一个它们用不到的东西；更糟的是 CI 会跟着装，第 6 步那条"SDK 缺失也能跑"的降级就再也验不到了。**"不装也能跑"不是口头承诺，是靠 CI 里真的不装来保证的。**

## 7.3. **第二步：配置怎么加**

在 `config.py` 里加一个 `ObsSettings`，挂进总的 `Settings`：

```python
class ObsSettings(BaseSettings):
    enabled: bool = Field(default=False, description="总开关：False 时不加载 langfuse SDK")  # 默认关
    public_key: str | None = Field(default=None)    # 项目公钥
    secret_key: str | None = Field(default=None)    # 项目私钥
    host: str = Field(default="http://127.0.0.1:3000")   # 服务端地址
    environment: str = Field(default="development")      # 环境标签（dev/staging/prod）
    sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)  # 采样率，1.0=全采
    flush_on_finish: bool = Field(default=True)     # 每请求结束就 flush（实时性的开关）
```

环境变量名是 `RAG_OBS__PUBLIC_KEY` 这种**双下划线**格式。原因在 `Settings` 的配置里：`env_nested_delimiter="__"`——用单下划线的话，`dense_dim`、`min_coverage` 这种字段名本身带下划线，就分不清哪是层级、哪是字段名。

| 变量 | 默认 | 作用 |
|---|---|---|
| `RAG_OBS__ENABLED` | `false` | 总开关，false 时 SDK 根本不 import |
| `RAG_OBS__PUBLIC_KEY` | 空 | 项目 public key |
| `RAG_OBS__SECRET_KEY` | 空 | 项目 secret key |
| `RAG_OBS__HOST` | `http://127.0.0.1:3000` | 服务端地址 |
| `RAG_OBS__ENVIRONMENT` | `development` | 打 tag 区分环境 |
| `RAG_OBS__SAMPLE_RATE` | `1.0` | 采样率（当前只透传给 SDK） |
| `RAG_OBS__FLUSH_ON_FINISH` | `true` | 每请求结束就 flush |

**加配置时顺手做的一件事**：`redacted()` 里只输出"配没配"，绝不输出 key 本身：

```python
def redacted() -> dict:
    """可安全打印的配置快照（只贴"配没配"，不贴密钥本身）。"""
    return {
        # …… 其余配置段省略 ……
        "obs": {"enabled": s.obs.enabled, "host": s.obs.host,
                "environment": s.obs.environment, "sample_rate": s.obs.sample_rate,
                # 只输出「配没配」，绝不输出 key 本身（与 llm.api_key_set 同一口径）
                "keys_set": bool(s.obs.public_key and s.obs.secret_key)},
    }
```

这个 dict 会进日志和 `/health`，一旦把 key 写进去，等于把密钥贴在监控大屏上。测试里专门有一条 `test_redacted_hides_keys` 守着这条红线。

## 7.4. **第三步：接口怎么定（`obs/protocol.py`，90 行）**

### 为什么是 Protocol，不是抽象基类

```python
class TraceSink(Protocol):
    active: bool      # 开关：False 时调用方直接走业务，不进入任何观测逻辑

    # —— 三个"开节点"的方法：都是上下文管理器，with 进/出各一次 ——
    def request_span(self, state: dict[str, Any]) -> AbstractContextManager[Any]: ...
    def node_span(self, name: str) -> AbstractContextManager[Any]: ...
    def generation_span(self, *, name: str, input: Any, model: str | None,
                        metadata: dict | None = None) -> AbstractContextManager[Any]: ...

    # —— 两个"收尾"动作：成功/失败各一个 ——
    def record_result(self, state: dict[str, Any]) -> None: ...
    def record_error(self, exc: BaseException) -> None: ...

    # —— 把队列推走 ——
    def flush(self) -> None: ...
```

Protocol 是"结构化鸭子类型"：**只要方法长得对，就算实现**，不需要继承。好处有两个——`NoopSink` 不用写 `class NoopSink(TraceSink)` 这种耦合；测试里的 `FakeSink` 只写自己用到的几个方法也能被当成 sink 用。抽象基类（ABC）要求显式继承，多一处耦合就多一处以后要改的地方。

### 为什么方法全是上下文管理器

`with` 保证"进得去就一定出得来"：块里抛异常，span 也会被正确结束，不会留一个永远不闭合的节点。如果设计成 `start_span()` / `end_span()` 两个普通方法，中间任何一次异常都会漏掉 `end`，树就歪了。

### 空实现为什么重要

```python
class NoopSink:
    """空实现：什么都不记，只为让调用方不用写 if 判断。"""

    active = False   # ← 就是这一个字段，决定调用方走"直通"还是"进观测"
```

`active` 这个字段是整层的开关：调用方只需要 `if not sink.active: 直接跑`，一行判断就是全部开销。三个场景会拿到它——配置没启用、缺 key、SDK 没装或初始化失败。

## 7.5. **第四步：真实现怎么写（`obs/langfuse_sink.py`，244 行）**

### ① 构造：惰性 import + 一个实例复用

```python
def __init__(self, obs: ObsSettings) -> None:
    # 第 1 步：惰性导入——只有真正构造时才要求装了 langfuse
    from langfuse import Langfuse

    # 第 2 步：建客户端，一个进程一个实例，随 Deps 复用
    self._client = Langfuse(
        public_key=obs.public_key, secret_key=obs.secret_key, host=obs.host,
        environment=obs.environment, sample_rate=obs.sample_rate,
        tracing_enabled=True,
    )
    # 第 3 步：标记激活 + 记住收尾策略
    self.active = True
    self._flush_on_finish = obs.flush_on_finish
```

`import langfuse` 放在函数里，不在文件开头——文件开头 import 的话，没装 SDK 的机器连模块都加载不了，第 3 步的"业务不依赖 SDK"就白做了。一个进程一个实例，随 `Deps` 复用，不每次请求新建。

### ② 请求级 span：名字、输入、身份属性

```python
@contextmanager
def request_span(self, state):
    # 第 1 步：开根 span，名字固定 rag-query，输入=问题
    root = self._client.start_as_current_observation(
        name="rag-query", as_type="span",
        input={"question": state.get("question", "")},
        metadata={"kb_name": state.get("kb_name"),
                  "groups": state.get("user_groups") or []},
    )
    # 第 2 步：把 session / user / tags 挂到 trace 上
    self._set_trace_attrs(root, session_id=..., user_id=...,
                          tags=["ragkit", f"kb:{kb}" if kb else "kb:auto"])
    # 第 3 步：进入上下文——with 块里的节点都挂到 root 下
    with root:
        yield root
```

session / user / tags 是 trace 级属性，v5 里要写到根 span 的 OTel 对象上：

```python
@staticmethod
def _set_trace_attrs(obs, *, session_id, user_id, tags):
    try:
        # 第 1 步：拿 OTel 原生 span（SDK 内部对象，拿不到就跳过）
        otel = getattr(obs, "_otel_span", None)
        if otel is None:
            return
        # 第 2 步：逐个写属性（键名是 Langfuse 约定的，别自己发明）
        otel.set_attribute("session.id", session_id)
        otel.set_attribute("user.id", user_id)
        otel.set_attribute("langfuse.trace.tags", tags)
    # 第 3 步：写失败只打 debug——属性是锦上添花，不能影响业务
    except Exception as exc:  # 观测属性失败不阻断主链路
        log.debug("trace 属性写入失败（不影响主链路）: %s", exc)
```

`_otel_span` 是 SDK 内部对象，用 `getattr` 取、取不到就跳过——SDK 升级改了内部结构，这层最多是"标签丢了"，不会崩。

### ③ 节点级和模型级 span

```python
@contextmanager
def node_span(self, name):
    # 节点一律记为 chain：它是"处理步骤"，不是模型调用
    with self._client.start_as_current_observation(name=name, as_type="chain"):
        yield

@contextmanager
def generation_span(self, *, name, input, model, metadata=None):
    # 模型调用记为 generation：只有这个类型会自动统计 token 和成本
    with self._client.start_as_current_observation(
        name=name, as_type="generation", model=model, input=input, metadata=metadata
    ) as gen:
        yield gen
```

模型调用必须是 `generation` 类型，Langfuse 才会统计 token 和成本；标成 `span` 就只是一根普通节点。

### ④ 成功收尾：写答案、摘要、四个分数

```python
def record_result(self, state):
    try:
        # 第 1 步：写输出和摘要（摘要只放小字段，context 全文不进来）
        self._client.update_current_span(
            output={"answer": state.get("answer", ""),
                    "citations": state.get("citations", [])},
            metadata=self._summary(state),
        )
        # 第 2 步：打四个分数——质量两条、省钱一条、延迟一条
        self._score("confidence", ..., "NUMERIC")
        self._score("grounded", 1.0 if state.get("grounded") else 0.0, "BOOLEAN")
        self._score("wiki_hit", 1.0 if state.get("wiki_hit") else 0.0, "BOOLEAN")
        if state.get("degraded"):
            self._score("degraded", 1.0, "BOOLEAN")
        # 第 3 步：按配置立刻推走（不推就等下一批）
        if self._flush_on_finish:
            self._client.flush()
    # 上报失败只打 debug：绝不影响已经算好的答案
    except Exception as exc:
        log.debug("record_result 失败（不影响主链路）: %s", exc)
```

`_summary()` 只放小字段——route / grounded / confidence / wiki_hit / degraded / rewrite_count / generate_retry / hits 数量 / timings / errors / warnings，**context 全文和 chunk 正文故意不放**：metadata 太大既拖慢上报，也会把用户文档内容灌进观测系统。

`latency_ms` 是各节点 timings 求和，所以每个请求在 UI 里都有一个可以直接排序的耗时分数。

### ⑤ 失败收尾：标 ERROR，但分数照打

```python
def record_error(self, exc):
    try:
        # 第 1 步：把当前 span 标成 ERROR，带上异常类型和消息
        self._client.update_current_span(
            level="ERROR",
            status_message=f"{type(exc).__name__}: {exc}",
        )
        # 第 2 步：失败请求也算"没落地"，grounded 打 0
        self._score("grounded", 0.0, "BOOLEAN")
        if self._flush_on_finish:
            self._client.flush()
    # 标记失败也只是 debug——业务异常由调用方原样抛出
    except Exception as inner:
        log.debug("record_error 失败: %s", inner)
```

注意：**record_error 只负责"标记"，业务异常由调用方原样抛出**。观测层吞掉的永远只是它自己的错误。

## 7.6. **第五步：`ObservableChat` 怎么包模型**

四个节点会调模型（rewrite / grade / generate / verify），如果每个节点里手写一遍 generation，就是四处重复。做法是在 bootstrap 里把 chat 包一层：

```python
class ObservableChat:
    def __init__(self, inner: Any, sink: TraceSink) -> None:
        self._inner = inner                      # 真正干活的模型
        self._sink = sink                        # 观测汇
        self.model = getattr(inner, "model", None)  # 记下来，generation 要带模型名

    def invoke(self, prompt: str) -> str:
        # 关掉观测：直接透传，连计时都不做
        if not self._sink.active:
            return self._inner.invoke(prompt)
        # invoke_messages 结构完全一样，只是把 generation 名字换成 llm.invoke_messages
        started = time.perf_counter()            # 第 1 步：掐表
        with self._sink.generation_span(name="llm.invoke", input=prompt,
                                        model=self.model) as gen:   # 第 2 步：开 generation
            output = self._inner.invoke(prompt)  # 第 3 步：真正调模型
            gen.update(output=output,            # 第 4 步：把输出和耗时补回去
                       metadata={"latency_ms": round((time.perf_counter() - started) * 1000, 1)})
            return output

    def __getattr__(self, name: str) -> Any:
        # 第 5 步：其余属性透传——supports_vision() 这类判断才不会被包装破坏
        return getattr(self._inner, name)
```

三个设计点：

1. **`active` 为假时直接透传**，连计时都不做——关掉观测就是零开销，不是"少一点开销"。
2. **两个入口都要包**：`invoke`（纯文本）和 `invoke_messages`（带图的消息列表），漏一个就会出现"图文问答在 UI 里没有模型调用"。
3. **`__getattr__` 必须透传**：`supports_vision(chat)` 这类能力判断是读属性的，包一层不透传会拿到 AttributeError，图文回答悄悄退化成纯文本，而且不报错——这是最难查的一类 bug。测试里 `test_attribute_passthrough` 专门盯着它。

## 7.7. **第六步：三个集成点怎么接**

### A. 构造：`bootstrap.py` 只加三行

```python
# 第 1 步：按配置造 sink（没开/缺 key/SDK 缺失都返回 NoopSink）
trace_sink = build_trace_sink(settings)
# 第 2 步：只有真模型才包（离线实现包了会破坏 isinstance 判断）
# 离线实现（ExtractiveLLM）不包观测：一是没有可观察的真实调用，
# 二是 Deps.offline 靠 isinstance 判离线，包一层会破坏这个判断
if trace_sink.active and not isinstance(chat, ExtractiveLLM):
    chat = ObservableChat(chat, trace_sink)
# 第 3 步：挂到 Deps，全链路从这一处拿到它
deps = Deps(..., trace_sink=trace_sink)
```

`isinstance(chat, ExtractiveLLM)` 这行别省——整条链路的"是否离线"判断都靠它（grade/verify/rewrite 在离线时走确定性分支），包装类不是 `ExtractiveLLM` 的实例，包了之后所有节点都会误判成在线。

### B. 请求级：`graph.run()` 包住整张图

```python
def run(state: dict, deps: Deps) -> dict:
    """graph.run() 的主体（节选）：根 span 包住整张图。"""
    # 第 1 步：取 sink（getattr 兜底：老实例可能没这个字段）
    sink = getattr(deps, "trace_sink", None)
    # 第 2 步：没开观测 → 直通，和没加这层时完全一样
    if sink is None or not getattr(sink, "active", False):
        return app.invoke(state)

    # 第 3 步：包住整张图，块里的节点 span 自动挂到根下
    with sink.request_span(state):
        try:
            result = app.invoke(state)      # 第 4 步：跑业务
        except Exception as exc:
            sink.record_error(exc)          # 第 5 步：标 ERROR……
            raise                           # ……然后原样抛出，不吞业务异常
        sink.record_result(result)          # 第 6 步：成功收尾（答案+摘要+分数）
        return result
```

`getattr(deps, "trace_sink", None)` 而不是 `deps.trace_sink`：`Deps` 是 dataclass，老代码/测试里手工构造的实例可能没有这个字段，用 getattr 兜底就不用改所有构造点。`nodes.py` 里对应字段也是默认 `None`。

### C. 节点级：九个 add_node 全部套包装

```python
def _trace_wrapped(name: str, fn, deps: Deps):
    sink = getattr(deps, "trace_sink", None)

    def wrapper(state: dict[str, Any]):
        # 没开观测：直接调原函数，只多一次属性判断
        if sink is None or not getattr(sink, "active", False):
            return fn(state, deps)
        # 开了：节点外面包一层 chain span，进出自动成对
        with sink.node_span(name):
            return fn(state, deps)

    return wrapper

# 九个节点注册时统一套包装（节点函数本身一行观测代码都没有）
graph.add_node("route",   _trace_wrapped("route",   node_route,   deps))
graph.add_node("rewrite", _trace_wrapped("rewrite", node_rewrite, deps))
# ... retrieve / grade / generate / verify / wiki / chitchat / clarify 同理
```

包装一次、注册九次，节点函数本身一行观测代码都没有——这是"单一集成点"的落地方式。

**别忘了第二个执行器**：langgraph 不可用时回落 `SimpleRunner`，它按顺序手工调节点，不经过上面那张图。所以 `SimpleRunner._step` 里有一份同样的判断：

```python
def _step(self, name: str, fn, state: dict[str, Any]) -> dict[str, Any]:
    """顺序执行一个节点；与 build_graph 一样在观测启用时包一层 span。"""
    sink = getattr(self.deps, "trace_sink", None)      # 第 1 步：取 sink
    if sink is None or not getattr(sink, "active", False):
        return fn(state, self.deps)                    # 第 2 步：没开就直通
    with sink.node_span(name):                         # 第 3 步：包 chain span
        return fn(state, self.deps)
```

漏了这一处，CI 环境（常常没装 langgraph）里节点 span 会全丢，而你本地看着一切正常。

## 7.8. **第七步：测试怎么验（`tests/test_obs.py`，10 个测试）**

整份测试不装 langfuse、不连网、不起 docker——用 `FakeSink` 和内存检索库把整条流程跑一遍。测的不是 SDK 行为，而是"**协议被正确调用了**"。

| 测试 | 验什么 | 对应承诺 |
|---|---|---|
| `test_disabled_by_default` | 默认构造出 `NoopSink`，`active=False` | 默认关 |
| `test_enabled_without_keys_degrades` | 开了但没 key → `NoopSink` | 二级降级 |
| `test_sdk_missing_degrades` | `sys.modules["langfuse"]=None` 模拟未安装 → `NoopSink` | 三级降级（CI 真实场景） |
| `test_run_records_spans_and_result` | 跑一次问答：request span 1 次、七个节点 span 都在、results 1 条 | 集成点接对了 |
| `test_run_without_sink_unchanged` | 不挂 sink 时结果正常 | 关掉不影响业务 |
| `test_noop_sink_zero_overhead_path` | 挂 `NoopSink` 跑完整链路不报错 | 空实现真的能当挡箭牌 |
| `test_invoke_records_generation` | 一次 `invoke` 记 1 条 generation，update 里带 output/model/latency_ms | 模型级集成 |
| `test_attribute_passthrough` | `chat.base_url` 能透传 | 包装不破坏能力判断 |
| `test_env_override` | `RAG_OBS__ENABLED=true` / `SAMPLE_RATE=0.5` 能生效 | 配置链路 |
| `test_redacted_hides_keys` | 快照里有 `keys_set`，没有 key 原文 | 密钥不泄漏 |

两个值得抄的手法：

1. **`sys.modules["langfuse"] = None`**：比真的卸载包更干净，import 会强制失败，且能在 `finally` 里恢复。
2. **`FakeSink` 只实现协议里的方法**（用列表记下来供断言）：因为接口是 Protocol，不需要继承，测试替身写起来就十来行。

跑法：

```bash
python -m unittest tests.test_obs -v
# 期望：10 tests OK（没装 langfuse 也应该全绿）
```

## 7.9. **第八步：评测怎么接**

`eval/langfuse_export.py` 两个函数 + 一个脚本，接法见第 6 章，这里只补"怎么写的"两个要点：

1. **不拉远端 dataset.items**，用本地列表直接构造 `data` 传给 `run_experiment`——少一次网络往返，也不吃 SDK 版本变化（远端 API 形态改过好几轮）。
2. **evaluator 复用本地指标函数**：`recall_at_k` / `hit_rate_at_k` / `mrr_at_k` / `answer_keyword_coverage` 都是 `eval/metrics.py` 里的纯函数，本地 eval 和 Langfuse 实验**用同一套口径算分**，两边数字才能对照。

```python
# 第 1 步：检索三指标——negative 类没有关键词，这个分支要跳过（否则 recall 被算成 0）
scores = [
    Evaluation(name="recall", value=round(recall_at_k(kws, texts), 4)),
    Evaluation(name="hit_rate", value=round(hit_rate_at_k(kws, texts), 4)),
    Evaluation(name="mrr", value=round(mrr_at_k(kws, texts), 4)),
]
# 第 2 步：有参考答案才加生成覆盖率（answer_coverage）
if reference:
    scores.append(Evaluation(name="answer_coverage",
                             value=round(answer_keyword_coverage(reference, answer), 4)))
```

negative 类没有关键词，检索三指标跳过——这个分支不写，negative 题的 recall 会被算成 0，把均值拉花。

## 7.10. **复刻时最容易漏的四件事**

| 容易漏 | 后果 | 检查方法 |
|---|---|---|
| `Deps.trace_sink` 没给默认 `None` | 老测试构造 `Deps` 直接 TypeError | 用 `getattr(deps, "trace_sink", None)` 兜底 |
| 只包了 langgraph，没包 `SimpleRunner` | 没装 langgraph 的环境节点 span 全丢 | 两个执行器各跑一次，对比节点数 |
| `ObservableChat` 没写 `__getattr__` | 图文回答悄悄退化成纯文本，不报错 | `test_attribute_passthrough` 这类测试必须有 |
| 在 `record_result` 里没 flush | UI 里要等几秒到几十秒才出现，误以为没接上 | 配 `flush_on_finish=true`，或请求收尾手动 flush |

# 8\. **部署：六个容器各干什么**

`docker-compose.langfuse.yml` 里七个服务，各司其职：

| 服务 | 端口 | 干什么 | 内存量级（经验值） |
|---|---|---|---|
| `langfuse-web` | 3000 | UI + ingestion API | 300~500 MB |
| `langfuse-worker` | 3030 | 异步消化队列、写库 | 300~500 MB |
| `clickhouse` | 8123 / 9000 | 存 trace 明细（列存，查询快） | **1~2 GB** |
| `postgres` | 5432 | 存项目、用户、数据集等元数据 | 200~300 MB |
| `redis` | 6379 | 队列缓冲 | < 100 MB |
| `minio` | 9090 | 存大字段/事件文件（S3 兼容） | < 200 MB |
| `langfuse-ai-gateway` | 3031 | 可选，AI 网关 | 100~200 MB |

**结论：整套至少要 2~3 GB 内存才稳**。你阿里云那台 1.7G 的 ECS 跑不动 ClickHouse，这套只适合本机 Docker 或单独一台机器。真要在 ECS 上跑，建议接 Langfuse Cloud，或者把 clickhouse 单独放一台。

国内拉镜像：`docker.langfuse.com` 经常拉不动，用镜像源替换后重打 tag（`swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/...` 这类），或者手动导镜像。compose 里注释写了这条。

安全默认值：除 web（3000）和 minio（9090）外，其余都只绑 `127.0.0.1`；`# CHANGEME` 标的密钥生产环境必须换。

---

# 9\. **常见坑（都实测撞过）**

| 现象 | 原因 | 修法 |
|---|---|---|
| UI 里什么都看不到，代码没报错 | span 还在批量队列里 | 手动 `flush()`；或调小 `flush_at` / `flush_interval` |
| 换了自定义 exporter 抓不到 span | SDK 按 public_key 单例，复用了旧 key | 每次探测换一个新的 public_key |
| 启动直接 `ValueError: invalid literal for int()` | `.env` 里 `LANGFUSE_TIMEOUT=10.0` | 改成整数 `10`，SDK 内部 `int()` 解析 |
| 并发下反馈分数打到别人的 trace 上 | 全局共享一个 `CallbackHandler`，`last_trace_id` 被覆盖 | 一请求一个 handler |
| Cloud 连不上，代理反而更糟 | 本机 Clash 代理对 Cloud 不通（实测 curl 000） | 直连，别配 `HTTPS_PROXY` |
| `client.api.trace.get` 不存在 | v5 里 `client.api.trace` 只有 delete | 读回来用 `client.api.observations.get_many(trace_id=...)` |
| `create_score(user_id=...)` 报 TypeError | 该参数不存在 | 用户信息放 `metadata={"user_id": ...}` |
| span 抓到了但父节点是空 | 没在 `with` 上下文里开子节点 | 子节点必须嵌在父 `with` 块内部 |
| 大盘 memory 涨得厉害 | ClickHouse + worker 常驻 | 单机开发限制 docker 内存，或接 Cloud |
| 压测时吞吐掉一半 | 每请求 flush 一次 HTTP | 关 `flush_on_finish`，攒批上报 |

---

# 10\. **面试口径**

**问：你们为什么要接 Langfuse？**
答：线上 RAG 的坏味道集中在两处——"检索没捞到"和"哪一步慢"，光看日志猜不出来。Langfuse 把每次请求的节点树、耗时、模型调用和分数结构化存下来，问题定位从翻日志变成看树。另外它把评测集变成 dataset，每轮调参是一次 experiment，能逐题对比，而不是跑完就覆盖。

**问：接观测会不会影响主链路？**
答：设计成旁路。三条约束：默认关、SDK 不装也能跑（CI 故意不装）、上报异常只打 debug 日志。实现上是一个 `TraceSink` 接口 + `NoopSink` 空实现，构造时三级降级（没开 → 缺 key → SDK 缺失/初始化失败），业务代码只依赖接口，不用写 if。

**问：三层 span 怎么挂成一棵树的？**
答：底子是 OpenTelemetry 的上下文栈。请求级开根 span，节点级在里面开 `chain`，模型调用再开 `generation`，`with` 退出时自动挂到当前父节点。不是手动传 parent，也是为什么节点函数里一行观测代码都没有。

**问：分数怎么用？**
答：四个分数——confidence 数值、grounded 布尔、wiki_hit 布尔、latency_ms 数值，直接对应"质量"和"延迟"两条线。加上 dataset 实验里的 recall/hit/mrr/coverage，调参就有依据。

**问：这套的边界在哪？**
答：三点。一是自托管六容器 2~3G 内存，小机器跑不动，生产更现实的是接 Cloud 或单独机器；二是 user 维度还没打通（现在恒 anonymous）；三是采样率配了没用上，高 QPS 要自己按请求丢。它是开发期的诊断工具，不是核心链路依赖。

**不要这样说 → 这样说**

| 不要说 | 应该说 |
|---|---|
| "接了个 Langfuse 做监控" | "做了三层 span 的旁路观测：请求/节点/模型调用，默认关、三级降级、不影响主链路" |
| "它会自动帮我记录" | "generation 类型自动统计 token 和成本，其他类型要自己 update 输入输出" |
| "分数就是准确率" | "分数是 confidence/grounded 这类运营指标，准确率要看 dataset 实验里的 evaluator" |

---

# 11\. **自测清单**

按顺序勾，全过说明这层是通的：

```text
[ ] 1. docker compose 起来后 http://127.0.0.1:3000 能打开，注册并建了项目
[ ] 2. .env 填了 RAG_OBS__ENABLED=true + 两个 key
[ ] 3. 跑一条 /chat：python scripts/query.py "什么是 Flink Checkpoint"
[ ] 4. UI Traces 里出现 rag-query，点开有 route/rewrite/retrieve/grade/generate/verify 节点
[ ] 5. 节点下能看到 llm.invoke（generation），带 model 名和耗时
[ ] 6. trace 右侧有 confidence / grounded / wiki_hit / latency_ms 四个分数
[ ] 7. 把 RAG_OBS__ENABLED 改回 false，再跑一次：请求正常、UI 不再新增
[ ] 8. pip uninstall langfuse 后再跑：启动正常、观测无操作（降级路径）
[ ] 9. python scripts/langfuse_eval.py --export-only 能导 dataset
[ ] 10. 跑两轮同 run_name 实验，UI 里能逐题对比
```

第 7、8 两条是这层的核心承诺——**关掉它、卸载它，项目行为完全不变**。这两条过不了，说明旁路没做干净。
