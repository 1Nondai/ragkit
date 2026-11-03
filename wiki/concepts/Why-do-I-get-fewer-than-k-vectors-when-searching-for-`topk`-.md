---
title: Why do I get fewer than k vectors when searching for `topk` vectors?
slug: Why-do-I-get-fewer-than-k-vectors-when-searching-for-`topk`-
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#7d1089b54074c8707facff30bab31273]
aliases: [Why, get, fewer, than, vectors]
---

Among the indexes that Milvus supports, IVF_FLAT and IVF_SQ8 implement the k-means clustering method. A data space is divided into `nlist` clusters and the inserted vectors are distributed to these clusters. Milvus then selects the `nprobe` nearest clusters and compares the distances between the target vector and all vectors in the selected clusters to return the final results.

If `nlist` and `topk` are large and nprobe is small, the number of vectors in the nprobe clusters may be less than `k`. Therefore, when you search for the `topk` nearest vectors, the number of returned vectors is less than `k`.

To avoid this, try setting `nprobe` larger and `nlist` and `k` smaller.

See [Vector Index](index.md) for more information.

## 相关

- [[How are the FLAT and IVF_FLAT indexes different?]]
- [[What are the main factors affecting recall?]]
- [[Similarity metrics]]
