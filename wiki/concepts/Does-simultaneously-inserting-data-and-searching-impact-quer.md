---
title: Does simultaneously inserting data and searching impact query performance?
slug: Does-simultaneously-inserting-data-and-searching-impact-quer
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [performance_faq.md#f21a390bfb31bffd2a4328cc6ecc4f4a]
aliases: [Does, simultaneously, inserting, data, and]
---

Insert operations are not CPU intensive. However, because new segments may not have reached the threshold for index building, Milvus resorts to brute-force search—significantly impacting query performance.

The `rootcoord.minSegmentSizeToEnableIndex` parameter determines the index-building threshold for a segment, and is set to 1024 rows by default. See [System Configuration](system_configuration.md) for more information.

## 相关

- [[Does Milvus support inserting and searching data simultaneously?]]
- [[Why do queries sometimes take longer on smaller datasets?]]
- [[What are the main factors affecting recall?]]
