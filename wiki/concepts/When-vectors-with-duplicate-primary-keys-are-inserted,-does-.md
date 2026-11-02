---
title: When vectors with duplicate primary keys are inserted, does Milvus treat it as an update operation?
slug: When-vectors-with-duplicate-primary-keys-are-inserted,-does-
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#abeec43327eb3089ba29835b959ae712]
aliases: [When, vectors, with, duplicate, primary]
---

No. Milvus does not currently support update operations and does not check if entity primary keys are duplicates. You are responsible for ensuring entity primary keys are unique, and if they aren't Milvus may contain multiple entities with duplicate primary keys.

If this occurs, which data copy will return when queried remains an unknown behavior. This limitation will be fixed in future releases.

## 相关

- [[Does Milvus support inserting and searching data simultaneously?]]
- [[Can vectors with duplicate primary keys be inserted into Milvus?]]
- [[Why do I get fewer than k vectors when searching for `topk` vectors?]]
