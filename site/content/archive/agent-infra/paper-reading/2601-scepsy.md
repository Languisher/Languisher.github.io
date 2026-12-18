---
url: /blog/agent-infra/paper-reading/2601-scepsy/
title: Scepsy and Aggregate LLM Pipelines
content_lang: en
date: '2026-06-16T09:32:52.520Z'
author: Nan Lin
draft: false
tags:
- Paper Notes
- Agent-Infra
categories:
- agent-infra
show_toc: true
aliases:
- /posts/2601-scepsy/
- /en/posts/2601-scepsy/
abbrlink: 2601-scepsy
description: An agent workflow can call a planner once, generate several candidates in parallel, and ask a judge to compare them.
---

An agent workflow can call a planner once, generate several candidates in parallel, and ask a judge to compare them. Different inputs can trigger different branches. Scepsy uses traces to estimate how many GPUs each model needs across a stream of such requests.

## One stage per model

The system records model identity, prompt, completion, and timing for each invocation. For model $m$, let $n_m$ denote the mean calls per workflow and $p_m$ the estimated parallelism among those calls. Profiling supplies a latency curve $L_m$ and sustainable call throughput $T_m$ for each candidate deployment.

At workflow arrival rate $\lambda$, model $m$ receives about $\lambda n_m$ calls per second. The paper's aggregate model estimates

$$
L_{\rm workflow}(\lambda)=\sum_m L_m(\lambda n_m)\frac{n_m}{p_m},
\qquad T_{\rm workflow}=\min_m\frac{T_m}{n_m}.
$$

Parallel calls can shorten elapsed time while still consuming the same number of model invocations. That is why $p_m$ appears only in the latency expression.

## A worked allocation

Suppose a generator handles 60 calls per second and receives six calls per workflow. A judge handles 18 calls per second and receives two. The stages support 10 and 9 workflows per second respectively. Increasing generator capacity alone leaves the bottleneck at 9. Doubling judge capacity shifts the bottleneck to the generator at 10.

These figures illustrate the equations. A real comparison also needs latency at the target load. For example, six calls with parallelism three and mean latency 0.4 seconds contribute about 0.8 seconds in the model.

## When traces change

The scheduler compares GPU shares, placement, and parallelism choices using the profiles. It refreshes workflow statistics when sustained shifts appear in live traces and weighs the gain before reconfiguring replicas. A change in the underlying model or hardware can require fresh profiles.

The aggregate pipeline predicts demand for a population. It does not reconstruct the exact critical path of an individual request, particularly when a rare branch dominates tail latency.

See [Scepsy, arXiv 2604.15186v3](https://arxiv.org/pdf/2604.15186v3), section 4, equations 1 and 2, and sections 5 and 6 on scheduling and placement.
