---
title: Does Milvus load the entire collection when partitions are specified for a search?
slug: Does-Milvus-load-the-entire-collection-when-partitions-are-s
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#da3619ce3c8a55a4332753d466cf2b53]
aliases: [Does, Milvus, load, the, entire]
---

No. Milvus has varied behavior. Data must be loaded to memory before searching.

- If you know which partitions your data are located in, call `load_partition()` to load the intended partition(s) *then* specify partition(s) in the `search()` method call.
- If you do not know the exact partitions, call `load_collection()` before calling `search()`.
- If you fail to load collections or partitions before searching, Milvus returns an error.

## 相关

- [[What is the maximum dataset size Milvus can handle?]]
- [[Does collection size impact query performance when searching in a specific partition?]]
- [[Why do I get fewer than k vectors when searching for `topk` vectors?]]
