---
title: Why did my changes to the configuration files not take effect?
slug: Why-did-my-changes-to-the-configuration-files-not-take-effec
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [operational_faq.md#e60b2bba76dc5dd987e578e2b5a64423]
aliases: [Why, did, changes, the, configuration]
---

Milvus does not support modification to configuration files during runtime. You must restart Milvus Docker for configuration file changes to take effect.

## 相关

- [[Why does Milvus return `illegal instruction` during startup?]]
- [[Can I share a Pulsar instance among multiple Milvus instances?]]
- [[Does Milvus load the entire collection when partitions are specified for a search?]]
