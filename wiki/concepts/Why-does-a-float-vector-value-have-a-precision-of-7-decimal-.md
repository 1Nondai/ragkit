---
title: Why does a float vector value have a precision of 7 decimal digits in Milvus?
slug: Why-does-a-float-vector-value-have-a-precision-of-7-decimal-
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#38f9dcb9101c7095824d332ed58ac5c4]
aliases: [Why, does, float, vector, value]
---

Milvus supports storing vectors as Float32 arrays. A Float32 value has a precision of 7 decimal digits. Even with a Float64 value, such as 1.3476964684980388, Milvus stores it as 1.347696. Therefore, when you retrieve such a vector from Milvus, the precision of the Float64 value is lost.

## 相关

- [[How does Milvus handle vector data types and precision?]]
- [[Why do I get fewer than k vectors when searching for `topk` vectors?]]
- [[Why Milvus?]]
