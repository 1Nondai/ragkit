---
title: Is Milvus available for concurrent search?
slug: Is-Milvus-available-for-concurrent-search
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#c56ad63fbaf64c04bdec134ede428332]
aliases: [Milvus, available, for, concurrent, search]
---

Yes. For queries on the same collection, Milvus concurrently searches the incremental and historical data. However, queries on different collections are conducted in series. Whereas the historical data can be an extremely huge dataset, searches on the historical data are relatively more time-consuming and essentially performed in series.

## 相关

- [[What is the maximum dataset size Milvus can handle?]]
- [[Does the query perform in memory? What are incremental data and historical data?]]
- [[Why do queries sometimes take longer on smaller datasets?]]
