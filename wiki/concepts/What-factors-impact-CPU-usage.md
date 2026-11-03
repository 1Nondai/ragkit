---
title: What factors impact CPU usage?
slug: What-factors-impact-CPU-usage
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [performance_faq.md#0dff11c68cdbfd52dda54f6a67a7c201]
aliases: [What, factors, impact, CPU, usage]
---

CPU usage increases when Milvus is building indexes or running queries. In general, index building is CPU intensive except when using Annoy, which runs on a single thread.

When running queries, CPU usage is affected by `nq` and `nprobe`. When `nq` and `nprobe` are small, concurrency is low and CPU usage stays low.

## 相关

- [[What are the main factors affecting recall?]]
- [[Does simultaneously inserting data and searching impact query performance?]]
- [[Why do queries sometimes take longer on smaller datasets?]]
