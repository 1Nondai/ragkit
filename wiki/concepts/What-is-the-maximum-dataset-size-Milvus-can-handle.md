---
title: What is the maximum dataset size Milvus can handle?
slug: What-is-the-maximum-dataset-size-Milvus-can-handle
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#59d7a5ab6d0263b00cb031250241c6d1]
aliases: [What, the, maximum, dataset, size]
---

Theoretically, the maximum dataset size Milvus can handle is determined by the hardware it is run on, specifically system memory and storage:

- Milvus loads all specified collections and partitions into memory before running queries. Therefore, memory size determines the maximum amount of data Milvus can query.
- When new entities and and collection-related schema (currently only MinIO is supported for data persistence) are added to Milvus, system storage determines the maximum allowable size of inserted data.

## 相关

- [[Does the query perform in memory? What are incremental data and historical data?]]
- [[What indexes and metrics are supported?]]
- [[Does Milvus load the entire collection when partitions are specified for a search?]]
