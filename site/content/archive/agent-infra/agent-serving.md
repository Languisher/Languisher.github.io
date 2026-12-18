---
url: /blog/agent-infra/agent-serving/
title: Scheduling Multi-Turn Agent Workloads
content_lang: en
date: '2026-06-16T09:35:12.593Z'
author: Nan Lin
draft: false
tags:
- Agent-Infra
categories:
- agent-serving
show_toc: true
aliases:
- /posts/agent-serving/
- /en/posts/agent-serving/
abbrlink: agent-serving
description: A model request can finish long before the user's task does.
---

A model request can finish long before the user's task does. Follow a single program across all of its model and tool calls to find where it waits.

## Three scheduling decisions

| Decision | State needed | What to measure |
| --- | --- | --- |
| Keep the KV cache during a tool call | Prefix length, memory pressure, and time until return | Saved prefill work and memory held while idle |
| Place a ready operator | Dependencies, model residency, worker load | End time of the last dependent operation |
| Divide GPUs among models | Calls per workflow, concurrency, per-model throughput | Completed workflows per second at a latency target |

Suppose a program spends 100 ms generating each of ten calls and queues for 80 ms before each call. Even with zero tool time, it takes 1.8 seconds. Halving queueing saves 400 ms. A measurement that starts when each model call is dispatched would miss this improvement.

## Reading path

Start with [the execution loop](/blog/agent-infra/agent-infra-main/). For GPU allocation across several models, see [the Scepsy example](/blog/agent-infra/paper-reading/2601-scepsy/). The other notes examine retention during tool waits, batch scheduling across CPU and GPU workers, and speculative tools.

For a replay, preserve the order of dependent calls and let a tool start only after its producer finishes. Track completed programs, time waiting on tools, time queued after each return, and cache occupancy. A higher hit rate can coexist with longer queues.

## Related reading

- [My agent serving reading notes](https://languisher.notion.site/agent-infra-serving?pvs=73) (Notion)
