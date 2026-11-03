---
title: Can I create index for a segment before inserting data into it?
slug: Can-I-create-index-for-a-segment-before-inserting-data-into-
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [operational_faq.md#5570a549556cb3d1b4e8bacb4ce6a0a1]
aliases: [Can, create, index, for, segment]
---

Yes, you can. But we recommend inserting data in batches, each of which should not exceed 256 MB, before indexing each segment.

## 相关

- [[Can indexes be created after inserting vectors?]]
- [[Can I share a Pulsar instance among multiple Milvus instances?]]
- [[Can I share an etcd instance among multiple Milvus instances?]]
