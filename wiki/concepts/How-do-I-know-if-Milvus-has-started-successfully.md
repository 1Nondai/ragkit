---
title: How do I know if Milvus has started successfully?
slug: How-do-I-know-if-Milvus-has-started-successfully
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [operational_faq.md#2fe6940c480dc5e9a968d1f84d4e4d6f]
aliases: [How, know, Milvus, has, started]
---

If Milvus is started using Docker Compose, run `docker ps` to observe how many Docker containers are running and check if Milvus services started correctly.

For Milvus standalone, you should be able to observe at least three running Docker containers, one being the Milvus service and the other two being etcd management and storage service. For more information, see [Installing Milvus Standalone](install_standalone-docker.md).

## 相关

- [[Is Docker the only way to install and run Milvus?]]
- [[I got an error when installing pymilvus on Windows. What shall I do?]]
- [[Troubleshooting]]
