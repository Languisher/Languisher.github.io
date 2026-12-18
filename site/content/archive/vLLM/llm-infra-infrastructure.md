---
url: /blog/vllm/llm-infra-infrastructure/
title: Reading the Code of LLM Inference Engines
content_lang: en
date: '2026-04-20T09:53:26.420Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- Nano-vLLM
- vLLM
categories:
- llm-inference-platform
- ai-infra
show_toc: true
aliases:
- /posts/llm-infra-infrastructure/
- /en/posts/llm-infra-infrastructure/
pin: 98
abbrlink: llm-infra-infrastructure
description: I follow one request from a Python call to a GPU forward pass and back.
---

I follow one request from a Python call to a GPU forward pass and back. The smaller engine makes the data structures easier to see. The vLLM walkthrough adds the boundaries between processes.

## Nano-vLLM

1. [LLMEngine](/blog/vllm/nano-vllm-engine/) owns the generation loop.
2. [Sequence](/blog/vllm/nano-vllm-sequence/) carries the state of a request.
3. [Scheduler](/blog/vllm/nano-vllm-scheduler/) selects the work for one iteration.
4. [BlockManager](/blog/vllm/nano-vllm-blockmanager/) translates logical token positions into cache blocks.
5. [ModelRunner](/blog/vllm/nano-vllm-model-runner/) prepares inputs, executes the model and samples tokens.

## vLLM V1

Start with the [architecture](/posts/vllm-v1/), then follow the [offline inference trace](/blog/vllm/vllm-system-offline-debug/). The [EngineCore and worker walkthrough](/posts/vllm-enginecore/) explains the two levels of communication.
