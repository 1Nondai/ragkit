---
title: Does Milvus support inserting and searching data simultaneously?
slug: Does-Milvus-support-inserting-and-searching-data-simultaneou
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#47f19c8562c7377ede875c43237e4a26]
aliases: [Does, Milvus, support, inserting, and]
---

Yes. Insert operations and query operations are handled by two separate modules that are mutually independent. From the client’s perspective, an insert operation is complete when the inserted data enters the message queue. However, inserted data are unsearchable until they are loaded to the query node. If the segment size does not reach the index-building threshold (512 MB by default), Milvus resorts to brute-force search and query performance may be diminished.

## 相关

- [[Does simultaneously inserting data and searching impact query performance?]]
- [[Why do queries sometimes take longer on smaller datasets?]]
- [[Does the query perform in memory? What are incremental data and historical data?]]
