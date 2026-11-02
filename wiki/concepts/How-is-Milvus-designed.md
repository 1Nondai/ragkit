---
title: How is Milvus designed?
slug: How-is-Milvus-designed
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [overview.md#7d90891cb0801c8caa7cf50ab0f65679, overview.md#3bf105a267552cd5cd2504ecb5252c46]
aliases: [How, Milvus, designed, How is Milvus designed]
---

As a cloud-native vector database, Milvus separates storage and computation by design. To enhance elasticity and flexibility, all components in Milvus are stateless. The system breaks down into four levels: - Access layer: The access layer is composed of a group of stateless proxies and serves as the front layer of the system and endpoint to users.
- Coordinator service: The coordinator service assigns tasks to the worker nodes and functions as the system's brain.
- Worker nodes: The worker nodes function as arms and legs and are dumb executors that follow instructions from the coordinator service and execute user-triggered DML/DDL commands.
- Storage: Storage is the bone of the system, and is responsible for data persistence. It comprises meta storage, log broker, and object storage.

bone of the system, and is responsible for data persistence. It comprises meta storage, log broker, and object storage.For more information, see [Architecture Overview](architecture_overview.md). ![Architecture](../../../assets/milvus_architecture.png "Milvus architecure.")

## 相关

- [[What is the maximum dataset size Milvus can handle?]]
- [[How are the FLAT and IVF_FLAT indexes different?]]
- [[Why do I get fewer than k vectors when searching for `topk` vectors?]]
