---
title: How to set `nlist` and `nprobe` for IVF indexes?
slug: How-to-set-`nlist`-and-`nprobe`-for-IVF-indexes
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [performance_faq.md#202c6a029015347867557dfc4e975fd3, performance_faq.md#4e72f8aed298d66d77506001451a9079]
aliases: [How, set, nlist, and, nprobe]
---

Setting `nlist` is scenario-specific. As a rule of thumb, the recommended value of `nlist` is `4 × sqrt(n)`, where `n` is the total number of entities in a segment. The size of each segment is determined by the `datacoord.segment.maxSize` parameter, which is set to 512 MB by default. The total number of entities in a segment n can be estimated by dividing `datacoord.segment.maxSize` by the size of each entity. Setting `nprobe` is specific to the dataset and scenario, and involves a trade-off between accuracy and query performance. We recommend finding the ideal value through repeated experimentation. The following charts are results from a test running on the sift50m dataset and IVF_SQ8 index, which compares recall and query performance of different `nlist`/`nprobe` pairs.

the sift50m dataset and IVF_SQ8 index, which compares recall and query performance of different `nlist`/`nprobe` pairs.![Accuracy test](../../../assets/accuracy_nlist_nprobe.png "Accuracy test.")
![Performance test](../../../assets/performance_nlist_nprobe.png "Performance test.")

## 相关

- [[How are the FLAT and IVF_FLAT indexes different?]]
- [[What are the main factors affecting recall?]]
- [[Does simultaneously inserting data and searching impact query performance?]]
