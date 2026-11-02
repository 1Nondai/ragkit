---
title: How does Milvus handle vector data types and precision?
slug: How-does-Milvus-handle-vector-data-types-and-precision
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#f51842dca9114396160138986916f924]
aliases: [How, does, Milvus, handle, vector]
---

Milvus supports Binary, Float32, Float16, and BFloat16 vector types.

- Binary vectors: Store binary data as sequences of 0s and 1s, used in image processing and information retrieval.
- Float32 vectors: Default storage with a precision of about 7 decimal digits. Even Float64 values are stored with Float32 precision, leading to potential precision loss upon retrieval.
- Float16 and BFloat16 vectors: Offer reduced precision and memory usage. Float16 is suitable for applications with limited bandwidth and storage, while BFloat16 balances range and efficiency, commonly used in deep learning to reduce computational requirements without significantly impacting accuracy.

## 相关

- [[Where does Milvus store data?]]
- [[Why does a float vector value have a precision of 7 decimal digits in Milvus?]]
- [[What is Milvus vector database?]]
