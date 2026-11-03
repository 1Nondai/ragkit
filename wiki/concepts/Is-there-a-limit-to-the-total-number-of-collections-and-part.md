---
title: Is there a limit to the total number of collections and partitions in Milvus?
slug: Is-there-a-limit-to-the-total-number-of-collections-and-part
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: true
tags: [content]
sources: [product_faq.md#3cab1f5b915f8196d28253fb46266f7c]
aliases: [there, limit, the, total, number]
---

Yes. You can create up to 65,535 collections in a Milvus instance. When calculating the number of existing collections, Milvus counts all collections with shards and partitions in them.

For example, let's assume you have already created 100 collections, with 2 shards and 4 partitions in 60 of them and with 1 shard and 12 partitions in the rest 40 collections. The current number of collections can be calculated as:

## 相关

- [[What is the maximum dataset size Milvus can handle?]]
- [[Can I share an etcd instance among multiple Milvus instances?]]
- [[Can I share a Pulsar instance among multiple Milvus instances?]]
