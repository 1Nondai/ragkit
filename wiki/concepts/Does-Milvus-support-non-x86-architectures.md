---
title: Does Milvus support non-x86 architectures?
slug: Does-Milvus-support-non-x86-architectures
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [product_faq.md#6f1f307676ac097870ad70422ac16994]
aliases: [Does, Milvus, support, non-x86, architectures]
---

Milvus cannot be installed or run on non-x86 platforms.

Your CPU must support one of the following instruction sets to run Milvus: SSE4.2, AVX, AVX2, AVX512. These are all x86-dedicated SIMD instruction sets.

## 相关

- [[Why does Milvus return `illegal instruction` during startup?]]
- [[Troubleshooting]]
- [[Does Milvus load the entire collection when partitions are specified for a search?]]
