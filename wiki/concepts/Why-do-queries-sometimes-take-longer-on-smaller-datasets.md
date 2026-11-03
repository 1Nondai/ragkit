---
title: Why do queries sometimes take longer on smaller datasets?
slug: Why-do-queries-sometimes-take-longer-on-smaller-datasets
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [performance_faq.md#8d9b38e9a5e9e00b700c9acce96b96fa]
aliases: [Why, queries, sometimes, take, longer]
---

Query operations are conducted on segments. indexes reduce the amount of time it takes to query a segment. If a segment has not been indexed, Milvus resorts to brute-force search on the raw data—drastically increasing query time.

Therefore, it usually takes longer to query on a small dataset (collection) because it has not built index. This is because the sizes of its segments have not reached the index-building threshold set by `rootCoord.minSegmentSizeToEnableindex`. Call `create_index()` to force Milvus to index segments that have reached the threshold but not yet been automatically indexed, significantly improving query performance.

## 相关

- [[Does simultaneously inserting data and searching impact query performance?]]
- [[Does Milvus support inserting and searching data simultaneously?]]
- [[Can indexes be created after inserting vectors?]]
