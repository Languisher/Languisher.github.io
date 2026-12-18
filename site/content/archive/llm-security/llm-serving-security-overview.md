---
url: /blog/llm-security/llm-serving-security-overview/
title: Security Risks in LLM Serving
content_lang: en
date: '2026-06-05T07:46:58.317Z'
author: Nan Lin
draft: false
tags:
- LLM-Security
categories:
- ai-infra-security
show_toc: true
aliases:
- /posts/llm-serving-security-overview/
- /en/posts/llm-serving-security-overview/
abbrlink: llm-serving-security-overview
description: On June 5, I presented a literature review at Inria on security risks in LLM serving systems.
---

On June 5, I presented a literature review at Inria on security risks in LLM serving systems. The slides cover the serving environment around the model.

[Literature Review on LLM Attacks (PDF)](/media/posts/llm-security/Attachments/report-jun-5-latest.pdf)

## Reading the slides

For each scenario, identify which resources tenants share, what a client can observe, and which isolation guarantee the deployment intends to provide. A shared cache, a shared scheduler, and a shared model endpoint have different trust boundaries.

When comparing mitigations, record both the protection they provide and their effect on latency, throughput, and memory use. Results from one serving configuration need to be rechecked when the scheduler or resource-sharing policy changes.
