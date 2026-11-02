---
title: Does the query perform in memory? What are incremental data and historical data?
slug: Does-the-query-perform-in-memory-What-are-incremental-data-a
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#d0889a69b986adb5f427f9d8a7501918]
aliases: [Does, the, query, perform, memory]
---

Yes. When a query request comes, Milvus searches both incremental data and historical data by loading them into memory. Incremental data are in the growing segments, which are buffered in memory before they reach the threshold to be persisted in storage engine, while historical data are from the sealed segments that are stored in the object storage. Incremental data and historical data together constitute the whole dataset to search.

## 相关

- [[Does Milvus support inserting and searching data simultaneously?]]
- [[What is the maximum dataset size Milvus can handle?]]
- [[Is Milvus available for concurrent search?]]
