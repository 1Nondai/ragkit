---
title: Index types
slug: Index-types
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: true
tags: [content]
sources: [overview.md#a1fa3d258fdbbbfcef697082776478a1, overview.md#b2dc96a2e14c3365f77692eec39ccdbf, overview.md#d254faedc67f6fa6c18914b5e85311c0]
aliases: [Index, types]
---

Most of the vector index types supported by Milvus use approximate nearest neighbors search (ANNS), including:

Most of the vector index types supported by Milvus use approximate nearest neighbors search (ANNS), including:- **HNSW**: HNSW is a graph-based index and is best suited for scenarios that have a high demand for search efficiency. There is also a GPU version **GPU_CAGRA**, thanks to Nvidia's contribution. - **FLAT**: FLAT is best suited for scenarios that seek perfectly accurate and exact search results on a small, million-scale dataset. There is also a GPU version **GPU_BRUTE_FORCE**. - **IVF_FLAT**: IVF_FLAT is a quantization-based index and is best suited for scenarios that seek an ideal balance between accuracy and query speed. There is also a GPU version **GPU_IVF_FLAT**. - **IVF_SQ8**: IVF_SQ8 is a quantization-based index and is best suited for scenarios that seek a significant reduction on disk, CPU, and GPU memory consumption as these resources are very limited.

cenarios that seek a significant reduction on disk, CPU, and GPU memory consumption as these resources are very limited.- **IVF_PQ**: IVF_PQ is a quantization-based index and is best suited for scenarios that seek high query speed even at the cost of accuracy. There is also a GPU version **GPU_IVF_PQ**. - **SCANN**: SCANN is similar to IVF_PQ in terms of vector clustering and product quantization. What makes them different lies in the implementation details of product quantization and the use of SIMD (Single-Instruction / Multi-data) for efficient calculation. - **DiskANN**: Based on Vamana graphs, DiskANN powers efficient searches within large datasets. See [Vector Index](index.md) for more details.

## 相关

- [[Why do I get fewer than k vectors when searching for `topk` vectors?]]
- [[What are the main factors affecting recall?]]
- [[Why do queries sometimes take longer on smaller datasets?]]
