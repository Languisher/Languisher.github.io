---
url: /blog/llm-infra/attention/flash-decoding/
title: Flash-Decoding for Long Contexts
content_lang: en
date: '2026-04-22T14:49:36.954Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- LLM-Attention
categories:
- ai-infra
show_toc: true
aliases:
- /posts/flash-decoding/
- /en/posts/flash-decoding/
lastmod: '2026-05-01T15:33:24.000Z'
abbrlink: flash-decoding
description: During ordinary autoregressive decoding, each active sequence typically contributes just one query per head.
---

During ordinary autoregressive decoding, each active sequence typically contributes just one query per head. A long history increases the work for that query without giving the kernel more query rows to distribute.

![One query tile scans several KV tiles](/media/posts/llm-infra/attention/Attachments/FlashAttentionV1.png)

[Animation of parallelism over query rows](https://crfm.stanford.edu/static/img/posts/2023-10-13-flashdecoding/parallelization.gif)

## Split the history

A streaming attention kernel can process the KV tiles sequentially. The recurrence looks serial because each new maximum changes the scale of the previous result. The [merge rule for online softmax](/blog/llm-infra/online-softmax/) also lets us compute independent partial results.

Give each thread block a range of keys and values. For split $i$, calculate its normalized output $o_i$ and log-sum-exp $z_i=m_i+\log l_i$. Skip empty splits. A second kernel performs the reduction.

```math
z_*=\max_i z_i,\qquad
o=\frac{\sum_i e^{z_i-z_*}o_i}{\sum_i e^{z_i-z_*}}.
```

If the two splits hold 90% and 10% of the total exponential mass, the answer is $0.9o_1+0.1o_2$. Taking their arithmetic mean would be wrong.

[Animation of parallelism over the KV sequence](https://crfm.stanford.edu/static/img/posts/2023-10-13-flashdecoding/parallelization_kv.gif)

The [Flash-Decoding implementation](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) spends extra memory and a reduction launch to expose more parallel work. This helps most when the context is long and the batch and head count alone leave the GPU underused.

## Related reading

- [FlashAttention from First Principles](/blog/llm-infra/attention/flash-attention-v1/)
- [How FlashAttention-2 Divides the Work](/blog/llm-infra/attention/flash-attention-v2/)
