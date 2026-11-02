---
title: Why does Milvus return `illegal instruction` during startup?
slug: Why-does-Milvus-return-`illegal-instruction`-during-startup
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [operational_faq.md#077c85d1d6eca76bdefabd052ad9c3a2]
aliases: [Why, does, Milvus, return, illegal]
---

Milvus requires your CPU to support a SIMD instruction set: SSE4.2, AVX, AVX2, or AVX512. CPU must support at least one of these to ensure that Milvus operates normally. An `illegal instruction` error returned during startup suggests that your CPU does not support any of the above four instruction sets.

See [CPU’s support for SIMD Instruction Set](prerequisite-docker.md).

## 相关

- [[Does Milvus support non-x86 architectures?]]
- [[Why did my changes to the configuration files not take effect?]]
- [[Does simultaneously inserting data and searching impact query performance?]]
