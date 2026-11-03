---
title: What's the difference between a search and a query?
slug: What's-the-difference-between-a-search-and-a-query
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#4767c28692bcc14ee755f56863c62c12]
aliases: [What, the, difference, between, search]
---

In Milvus, a vector similarity search retrieves vectors based on similarity calculation and vector index acceleration. Unlike a vector similarity search, a vector query retrieves vectors via scalar filtering based on a boolean expression. The boolean expression filters on scalar fields or the primary key field, and it retrieves all results that match the filters. In a query, neither similarity metrics nor vector index is involved.

## 相关

- [[How are the FLAT and IVF_FLAT indexes different?]]
- [[Why do I get fewer than k vectors when searching for `topk` vectors?]]
- [[What are the main factors affecting recall?]]
