---
title: Why is the time in the log files different from the system time?
slug: Why-is-the-time-in-the-log-files-different-from-the-system-t
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [operational_faq.md#604f651150dce06e62ec683bd0ac8485]
aliases: [Why, the, time, log, files]
---

The time difference is usually due to the fact that the host machine does not use Coordinated Universal Time (UTC).

The log files inside the Docker image use UTC by default. If your host machine does not use UTC, this issue may occur.

## 相关

- [[Troubleshooting]]
- [[Why does Milvus return `illegal instruction` during startup?]]
- [[Why do queries sometimes take longer on smaller datasets?]]
