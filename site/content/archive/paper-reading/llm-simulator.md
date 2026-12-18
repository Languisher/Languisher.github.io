---
url: /blog/paper-reading/llm-simulator/
title: Emulating LLM Serving with Revati and LLM-Emu
content_lang: en
date: '2026-05-24T20:24:04.974Z'
author: Nan Lin
draft: false
tags:
- LLM Simulation
categories:
- llm-simulator
- ai-infra
show_toc: true
aliases:
- /posts/llm-simulator/
- /en/posts/llm-simulator/
abbrlink: llm-simulator
description: How many deployment configurations can I afford to test before committing to a cluster layout? The answer depends as much on the cost of collecting reliable
  latency distributions as on the number of GPUs available.
---

How many deployment configurations can I afford to test before committing to a cluster layout? The answer depends as much on the cost of collecting reliable latency distributions as on the number of GPUs available.

## Why emulate a deployment?

For a model such as Qwen3-235B-A22B, the choices include tensor, pipeline and expert parallelism, batch limits, prompt chunk size, KV eviction policy, request routing and whether prefill and decode share workers. Even limiting parallel degrees to 1–8, batch sizes to 1–256 and chunk sizes to 256–8,192 tokens leaves many combinations. Hardware and model constraints eliminate some of them.

For an illustrative budget, assume 100 configurations, 64 GPUs and two to four hours per run. That costs 12,800–25,600 GPU-hours. At hypothetical rates of USD 2.50 to USD 7 per GPU-hour, the range is USD 32,000 to USD 179,200. These figures illustrate the arithmetic and are not a cloud price quote.

## Simulation and emulation

A discrete-event simulator can implement a scheduler, cache allocator and router, estimate the cost of a batch, and advance a simulated clock to the next event. It can evaluate many configurations quickly. Fidelity depends on the reconstructed policy as well as on the timing model. A small difference in preemption order can change later batch shapes. Framework updates can change those decisions again.

An emulator can keep the serving runtime and substitute a model for device execution. This preserves more of the original control flow. It still needs to supply every result the control plane observes, including completion events, memory availability and request termination.

## Revati

[Revati, v1](https://arxiv.org/abs/2601.00397v1), Sections 3–4 and Algorithm 2, studies how to advance time while running real concurrent processes.

A first attempt would intercept device calls, for example through a preloaded library, and sleep for a predicted duration. This removes the GPU requirement but still spends wall time waiting. Simply letting each process jump to its own next event can violate causality if another process sends an earlier message.

![A conservative timekeeper waits for safe targets from the participating actors](/media/posts/paper-reading/Attachments/revati-convervative-approaches.png)

An optimistic simulation could roll back after discovering an ordering violation. Rolling back unmodified runtime processes and their external effects is difficult. Revati uses a conservative protocol. Its virtual clock is wall time plus a shared offset. A simplified view of the timekeeper is

```text
record the requesting actor's target time
when every registered actor has a pending target:
    earliest = minimum of the pending targets
    offset = max(offset, earliest - wall_time())
    notify waiting actors of the updated offset
    refresh the pending set for the next round
```

An actor with more time left must wait again. Wall time continues to advance even if the timekeeper cannot jump. A timeout therefore allows progress at ordinary speed.

The emulator distinguishes large compute buffers from data that steer execution. Weights and KV payloads may only need virtual storage, while control information must remain accessible. If actual model outputs affect the route, stopping condition or acceptance of speculative tokens, a timing prediction alone cannot reproduce those decisions.

## LLM-Emu

[LLM-Emu, v1](https://arxiv.org/abs/2605.00616v1), Sections 3–4, keeps the online endpoint on wall time. It replaces model execution with a latency oracle and a timer-completed future.

![Profiling real steps and replaying sampled latencies inside the runtime](/media/posts/paper-reading/Attachments/LLM-Emu.png)

1. Record step latency, total scheduled tokens and concurrent requests on a real deployment.
2. Build separate distributions for decode-only steps and steps with prefill. Within each family, group samples by token count and concurrency.
3. At runtime, select the appropriate bucket, use a fallback when observations are sparse, and sample a duration.
4. Complete the future after that interval with synthetic output so the normal runtime can continue scheduling.

This lets live arrivals, queueing and asynchronous callbacks interact with the sampled delays. It also means the run lasts approximately as long as the traffic being replayed. A profile from one model, hardware setup and workload can miss important effects in another.

## What I would validate

For a scheduler comparison I would first compare batch composition, cache occupancy and preemption events against a hardware trace. Then I would compare TTFT and inter-token latency distributions, including their tails. Matching the median step time alone can hide a different queueing process.

The [LLM-Emu repository](https://github.com/AKafakA/llm-emu) is a starting point for examining the executor integration. The single-process path in these notes does not establish clock synchronization across a multi-node deployment.
