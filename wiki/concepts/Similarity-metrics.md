---
title: Similarity metrics
slug: Similarity-metrics
type: concept
created: 2026-11-02
updated: 2026-11-02
confidence: medium
contested: false
volatile: false
tags: [content]
sources: [overview.md#4aba2daa0edc5fe797b8d3e959358947, overview.md#584c39657f3a7d80838a17fe16d1873a]
aliases: [Similarity, metrics]
---

In Milvus, similarity metrics are used to measure similarities among vectors. Choosing a good distance metric helps improve classification and clustering performance significantly. Depending on the input data forms, specific similarity metric is selected for optimal performance. The metrics that are widely used for floating point embeddings include:

rity metric is selected for optimal performance. The metrics that are widely used for floating point embeddings include:- **Cosine**: This metric is normalized IP, generally used in text similarity search (NLP).
- **Euclidean distance (L2)**: This metric is generally used in the field of computer vision (CV).
- **Inner product (IP)**: This metric is generally used in the field of natural language processing (NLP).
The metrics that are widely used for binary embeddings include:
- **Hamming**: This metric is generally used in the field of natural language processing (NLP).
- **Jaccard**: This metric is generally used in the field of molecular similarity search. See [Similarity Metrics](metric.md#floating) for more information.

## 相关

- [[Why do I get fewer than k vectors when searching for `topk` vectors?]]
- [[What indexes and metrics are supported?]]
- [[Does simultaneously inserting data and searching impact query performance?]]
