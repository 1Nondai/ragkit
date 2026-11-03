---
title: Can I share a MinIO instance among multiple Milvus instances?
slug: Can-I-share-a-MinIO-instance-among-multiple-Milvus-instances
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [operational_faq.md#4647cf3c20c750d21356578094203bfc]
aliases: [Can, share, MinIO, instance, among]
---

Yes, you can share a MinIO instance among multiple Milvus instances. To do so, you need to change `minio.rootPath` to a unique value for each Milvus instance in the configuration files of each before starting them.

## 相关

- [[Can I share an etcd instance among multiple Milvus instances?]]
- [[Can I share a Pulsar instance among multiple Milvus instances?]]
- [[Is there a limit to the total number of collections and partitions in Milvus?]]
