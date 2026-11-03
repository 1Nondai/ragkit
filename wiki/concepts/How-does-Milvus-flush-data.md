---
title: How does Milvus flush data?
slug: How-does-Milvus-flush-data
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#99129ad6ac8575ce835942919bc736e2]
aliases: [How, does, Milvus, flush, data]
---

Milvus returns success when inserted data are loaded to the message queue. However, the data are not yet flushed to the disk. Then Milvus' data node writes the data in the message queue to persistent storage as incremental logs. If `flush()` is called, the data node is forced to write all data in the message queue to persistent storage immediately.

## 相关

- [[Does Milvus support inserting and searching data simultaneously?]]
- [[Does Milvus load the entire collection when partitions are specified for a search?]]
- [[Where does Milvus store data?]]
