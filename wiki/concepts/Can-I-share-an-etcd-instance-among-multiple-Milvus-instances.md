---
title: Can I share an etcd instance among multiple Milvus instances?
slug: Can-I-share-an-etcd-instance-among-multiple-Milvus-instances
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [operational_faq.md#da14522494874ac90fb4f029559e5d90]
aliases: [Can, share, etcd, instance, among]
---

Yes, you can share an etcd instance among multiple Milvus instances. To do so, you need to change `etcd.rootPath` to a separate value for each Milvus instance in the configuration files of each before starting them.

## 相关

- [[Can I share a Pulsar instance among multiple Milvus instances?]]
- [[Can I share a MinIO instance among multiple Milvus instances?]]
- [[Is there a limit to the total number of collections and partitions in Milvus?]]
