---
title: How are the FLAT and IVF_FLAT indexes different?
slug: How-are-the-FLAT-and-IVF_FLAT-indexes-different
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#262c425efb928a9e7f282b96c54fcf17, product_faq.md#a9daa51e0c77213596201b2bf1310390]
aliases: [How, are, the, FLAT, and]
---

The IVF_FLAT index divides vector space into list clusters. At the default list value of 16,384, Milvus compares the distances between the target vector and the centroids of all 16,384 clusters to return probe nearest clusters. Milvus then compares the distances between the target vector and the vectors in the selected clusters to get the nearest vectors. Unlike IVF_FLAT, FLAT directly compares the distances between the target vector and every other vector. When the total number of vectors approximately equals nlist, there is little distance between IVF_FLAT and FLAT in terms of calculation requirements and search performance. However, as the number of vectors exceeds nlist by a factor of two or more, IVF_FLAT begins to demonstrate performance advantages.

s the number of vectors exceeds nlist by a factor of two or more, IVF_FLAT begins to demonstrate performance advantages.See [Vector Index](index.md) for more information.

## 相关

- [[Why do I get fewer than k vectors when searching for `topk` vectors?]]
- [[What are the main factors affecting recall?]]
- [[How to set `nlist` and `nprobe` for IVF indexes?]]
