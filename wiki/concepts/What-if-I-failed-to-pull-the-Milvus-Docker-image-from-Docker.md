---
title: What if I failed to pull the Milvus Docker image from Docker Hub?
slug: What-if-I-failed-to-pull-the-Milvus-Docker-image-from-Docker
type: concept
created: 2026-10-31
updated: 2026-10-31
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [operational_faq.md#8c03eeae54777d07e0678818202defd8]
aliases: [What, failed, pull, the, Milvus]
---

If you failed to pull the Milvus Docker image from Docker Hub, try adding other registry mirrors. 

Users from Mainland China can add the URL "https://registry.docker-cn.com" to the registry-mirrors array in **/etc.docker/daemon.json**.

## 相关

- [[Is Docker the only way to install and run Milvus?]]
- [[API access]]
- [[I got an error when installing pymilvus on Windows. What shall I do?]]
