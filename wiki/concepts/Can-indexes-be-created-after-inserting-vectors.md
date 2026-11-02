---
title: Can indexes be created after inserting vectors?
slug: Can-indexes-be-created-after-inserting-vectors
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#7a11db9804a48aef019565a46fac5abe]
aliases: [Can, indexes, created, after, inserting]
---

Yes. If an index has been built for a collection by `create_index()` before, Milvus will automatically build an index for subsequently inserted vectors. However, Milvus does not build an index until the newly inserted vectors fill an entire segment and the newly created index file is separate from the previous one.

## 相关

- [[Does Milvus support inserting and searching data simultaneously?]]
- [[Why do queries sometimes take longer on smaller datasets?]]
- [[What indexes and metrics are supported?]]
