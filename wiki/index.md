# Wiki 索引

> 自动生成。共 89 页。按首字分组，每条一行：链接 + 一句话摘要。
> 读这一页就能找到要看的页面，不用翻目录。

## A

- [[API access]] — Milvus has client libraries wrapped on top of the Milvus API that can be used to…

## C

- [[Can I create index for a segment before inserting data into it?]] — Yes, you can. But we recommend inserting data in batches, each of which should n…
- [[Can I deploy Milvus when disconnected from the Internet?]] — Yes. You can install Milvus in an offline environment. See [Install Milvus Offli…
- [[Can I install Milvus on Windows?]] — Yes. You can install Milvus on Windows either by compiling from source code or f…
- [[Can I share a MinIO instance among multiple Milvus instances?]] — Yes, you can share a MinIO instance among multiple Milvus instances. To do so, y…
- [[Can I share a Pulsar instance among multiple Milvus instances?]] — Yes, you can share a Pulsar instance among multiple Milvus instances. To do so, …
- [[Can I share an etcd instance among multiple Milvus instances?]] — Yes, you can share an etcd instance among multiple Milvus instances. To do so, y…
- [[Can indexes be created after inserting vectors?]] — Yes. If an index has been built for a collection by `create_index()` before, Mil…
- [[Can vectors with duplicate primary keys be inserted into Milvus?]] — Yes. Milvus does not check if vector primary keys are duplicates.

## D

- [[Developer tools]] — Milvus is supported by rich APIs and tools to facilitate DevOps.
- [[Does collection size impact query performance when searching in a specific partition?]] — No. If partitions for a search are specified, Milvus searches the specified part…
- [[Does Milvus load the entire collection when partitions are specified for a search?]] — No. Milvus has varied behavior. Data must be loaded to memory before searching.
- [[Does Milvus support Apple M1 CPU?]] — Current Milvus release does not support Apple M1 CPU.
- [[Does Milvus support inserting and searching data simultaneously?]] — Yes. Insert operations and query operations are handled by two separate modules …
- [[Does Milvus support message engines other than Pulsar?]] — Yes. Kafka is supported in Milvus 2.1.0.
- [[Does Milvus support non-x86 architectures?]] — Milvus cannot be installed or run on non-x86 platforms.
- [[Does simultaneously inserting data and searching impact query performance?]] — Insert operations are not CPU intensive. However, because new segments may not h…
- [[Does the query perform in memory? What are incremental data and historical data?]] — Yes. When a query request comes, Milvus searches both incremental data and histo…

## E

- [[Embedding vectors]] — An embedding vector is a feature abstraction of unstructured data, such as email…
- [[EUV光刻技术背景与制程需求]] — 极紫外光刻（EUV, Extreme Ultraviolet Lithography）是当前半导体制造中实现7nm及更先进制程的核心技术
- [[EUV光刻胶的特殊性要求]] — EUV光刻胶与传统光刻胶存在本质差异：
- [[Example applications]] — Milvus makes it easy to add similarity search to your applications. Example appl…

## H

- [[How are the FLAT and IVF_FLAT indexes different?]] — The IVF_FLAT index divides vector space into list clusters. At the default list …
- [[How do I know if Milvus has started successfully?]] — If Milvus is started using Docker Compose, run `docker ps` to observe how many D…
- [[How does Milvus flush data?]] — Milvus returns success when inserted data are loaded to the message queue. Howev…
- [[How does Milvus handle vector data types and precision?]] — Milvus supports Binary, Float32, Float16, and BFloat16 vector types.
- [[How is Milvus designed?]] — As a cloud-native vector database, Milvus separates storage and computation by d…
- [[How much does Milvus cost?]] — Milvus is a 100% free open-source project.
- [[How to set `nlist` and `nprobe` for IVF indexes?]] — Setting `nlist` is scenario-specific. As a rule of thumb, the recommended value …

## I

- [[I got an error when installing pymilvus on Windows. What shall I do?]] — It is not recommended to install PyMilvus on Windows. But if you have to install…
- [[Index types]] — Most of the vector index types supported by Milvus use approximate nearest neigh…
- [[Introduction]] — This page aims to give you an overview of Milvus by answering several questions.…
- [[Is Docker the only way to install and run Milvus?]] — Docker is an efficient way to deploy Milvus, but not the only way. You can also …
- [[Is Milvus available for concurrent search?]] — Yes. For queries on the same collection, Milvus concurrently searches the increm…
- [[Is Milvus scalable?]] — Yes. You can deploy Milvus cluster with multiple nodes via Helm Chart on Kuberne…
- [[Is there a limit to the total number of collections and partitions in Milvus?]] — Yes. You can create up to 65,535 collections in a Milvus instance. When calculat…

## K

- [[Key concepts]] — In case you are new to the world of vector database and similarity search, read …

## M

- [[Milvus ecosystem tools]] — The Milvus ecosystem provides helpful tools including:

## O

- [[operational_faq.md]] — ---
- [[overview.md]] — ---

## P

- [[performance_faq.md]] — ---
- [[product_faq.md]] — ---

## S

- [[Similarity metrics]] — In Milvus, similarity metrics are used to measure similarities among vectors. Ch…
- [[Still have questions?]] — You can:

## T

- [[Troubleshooting]] — This page lists common issues that may occur when running Milvus, as well as pos…
- [[troubleshooting.md]] — ---

## U

- [[Unstructured data]] — Unstructured data, including images, video, audio, and natural language, is info…

## V

- [[Vector similarity search]] — Vector similarity search is the process of comparing a vector to a database to f…

## W

- [[What are the main factors affecting recall?]] — Recall is affected mainly by index type and search parameters.
- [[What data types does Milvus support on the primary key field?]] — In current release, Milvus supports both INT64 and string.
- [[What factors impact CPU usage?]] — CPU usage increases when Milvus is building indexes or running queries. In gener…
- [[What if I failed to pull the Milvus Docker image from Docker Hub?]] — If you failed to pull the Milvus Docker image from Docker Hub, try adding other …
- [[What indexes and metrics are supported?]] — Indexes are an organization unit of data. You must declare the index type and si…
- [[What is Milvus vector database?]] — Milvus was created in 2019 with a singular goal: store, index, and manage massiv…
- [[What is normalization? Why is normalization needed?]] — Normalization refers to the process of converting a vector so that its norm equa…
- [[What is the maximum amount of data that can be added per insert operation?]] — An insert operation must not exceed 1,024 MB in size. This is a limit imposed by…
- [[What is the maximum dataset size Milvus can handle?]] — Theoretically, the maximum dataset size Milvus can handle is determined by the h…
- [[What is the maximum length of self-defined entity primary keys?]] — Entity primary keys must be non-negative 64-bit integers.
- [[What is the maximum vector dimension supported in Milvus?]] — Milvus can manage vectors with up to 32,768 dimensions by default. You can incre…
- [[What's next]] — - Get started with a 3-minute tutorial:
- [[What's the difference between a search and a query?]] — In Milvus, a vector similarity search retrieves vectors based on similarity calc…
- [[When vectors with duplicate primary keys are inserted, does Milvus treat it as an update operation?]] — No. Milvus does not currently support update operations and does not check if en…
- [[Where can I find the logs generated by Milvus?]] — The Milvus log is printed to stout (standard output) and stderr (standard error)…
- [[Where does Milvus store data?]] — Milvus deals with two types of data, inserted data and metadata. 
- [[Why did my changes to the configuration files not take effect?]] — Milvus does not support modification to configuration files during runtime. You …
- [[Why do Euclidean distance (L2) and inner product (IP) return different results?]] — For normalized vectors, Euclidean distance (L2) is mathematically equivalent to …
- [[Why do I get fewer than k vectors when searching for `topk` vectors?]] — Among the indexes that Milvus supports, IVF_FLAT and IVF_SQ8 implement the k-mea…
- [[Why do queries sometimes take longer on smaller datasets?]] — Query operations are conducted on segments. indexes reduce the amount of time it…
- [[Why does a float vector value have a precision of 7 decimal digits in Milvus?]] — Milvus supports storing vectors as Float32 arrays. A Float32 value has a precisi…
- [[Why does Milvus return `illegal instruction` during startup?]] — Milvus requires your CPU to support a SIMD instruction set: SSE4.2, AVX, AVX2, o…
- [[Why does the data in MinIO remain after the corresponding collection is dropped?]] — Data in MinIO is designed to remain for a certain period of time for the conveni…
- [[Why is the time in the log files different from the system time?]] — The time difference is usually due to the fact that the host machine does not us…
- [[Why is there no vector data in etcd?]] — etcd stores Milvus module metadata; MinIO stores entities.
- [[Why Milvus?]] — - High performance when conducting vector search on massive datasets.

## 产

- [[产业现状与突破方向]] — 当前领先的化学放大胶（CAR, Chemically Amplified Resist）和负显影胶（n-CAR）仍在改进中

## 介

- [[介电层表面钝化]] — 对SiO₂等介质层进行：

## 光

- [[光子-材料相互作用控制]] — EUV光刻胶的化学反应主要由二次电子触发，而非直接光化学反应

## 工

- [[工艺集成障碍]] — 在7nm以下节点，EUV光刻胶面临多重工艺匹配问题：

## 材

- [[材料组分优化难题]] — 先进EUV光刻胶采用分子玻璃（Molecular Glass）或金属氧化物（Metal-Oxide）体系：

## 核

- [[核心工艺参数优化]] — 1. **功率密度**：通常控制在0.1-10 W/cm²，过高会导致表面晶格损伤

## 物

- [[物理性能测试]] — - **原子力显微镜(AFM, Atomic Force Microscopy)**：表面粗糙度(Ra)测量精度达0.1 nm

## 等

- [[等离子体原子层沉积(PE-ALD, Plasma Enhanced Atomic Layer Deposition)]] — 结合等离子体活性的ALD技术：
- [[等离子体处理的基本原理与作用机制]] — 等离子体(Plasma)是物质的第四种状态，由离子、电子、中性原子/分子以及自由基组成的电离气体
- [[等离子体源选择]] — - **电容耦合等离子体(CCP, Capacitively Coupled Plasma)**：简单经济，但离子能量分布宽（适合块体材料处理）

## 脉

- [[脉冲等离子体(Pulsed Plasma)技术]] — 通过调制占空比（典型值10-50%）实现：

## 表

- [[表面化学分析]] — - **X射线光电子能谱(XPS, X-ray Photoelectron Spectroscopy)**：定量分析元素价态变化（检测限0.1 at%）
- [[表面清洁与去污]] — 等离子体处理能有效去除半导体表面的有机污染物（光刻胶残留、油脂等）和金属杂质
- [[表面能改性]] — 通过改变表面化学组成调控润湿性（亲/疏水性）：

## 选

- [[选择性等离子体处理]] — 通过掩模或局域化等离子体实现：
