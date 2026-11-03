---
title: What are the main factors affecting recall?
slug: What-are-the-main-factors-affecting-recall
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [operational_faq.md#91906910f7389305c8a7f7df1891b459]
aliases: [What, are, the, main, factors]
---

Recall is affected mainly by index type and search parameters.

For FLAT index, Milvus takes an exhaustive scan within a collection, with a 100% return.

For IVF indexes, the nprobe parameter determines the scope of a search within the collection. Increasing nprobe increases the proportion of vectors searched and recall, but diminishes query performance.

For HNSW index, the ef parameter determines the breadth of the graph search. Increasing ef increases the number of points searched on the graph and recall, but diminishes query performance.

For more information, see [Vector Indexing](https://www.zilliz.com/blog/Accelerating-Similarity-Search-on-Really-Big-Data-with-Vector-Indexing).

## 相关

- [[Does simultaneously inserting data and searching impact query performance?]]
- [[Why do I get fewer than k vectors when searching for `topk` vectors?]]
- [[How are the FLAT and IVF_FLAT indexes different?]]
