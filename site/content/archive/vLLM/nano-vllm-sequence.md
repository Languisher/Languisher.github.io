---
url: /blog/vllm/nano-vllm-sequence/
title: Nano-vLLM, Part 2 — The State of a Sequence
content_lang: en
date: '2026-04-20T13:24:46.446Z'
author: Nan Lin
draft: false
tags:
- LLM-Infra
- Nano-vLLM
categories:
- llm-inference-platform
- ai-infra
show_toc: true
aliases:
- /posts/nano-vllm-sequence/
- /en/posts/nano-vllm-sequence/
abbrlink: nano-vllm-sequence
description: A prompt starts as text or a list of integers.
---

A prompt starts as text or a list of integers. Once the engine admits it, the scheduler needs a stable identifier, a place to record progress and a way to find the stored keys and values.

## Creating a request

```python
# https://github.com/GeeeekExplorer/nano-vllm/blob/812eb1c1e434576c0b7ae64d2cefb937aa80399d/nanovllm/engine/llm_engine.py#L43-L46
def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
    if isinstance(prompt, str):
        prompt = self.tokenizer.encode(prompt)

    seq = Sequence(prompt, sampling_params)

    self.scheduler.add(seq)
```

The constructor below is excerpted from the revision linked in the code. It reads the final token immediately, so this path assumes a nonempty input.

```python
# https://github.com/GeeeekExplorer/nano-vllm/blob/812eb1c1e434576c0b7ae64d2cefb937aa80399d/nanovllm/engine/sequence.py#L14
class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0    # tokens that don't need prefill
        self.num_scheduled_tokens = 0
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
```

## Four counts worth distinguishing

| Field | What it tracks |
|---|---|
| `num_prompt_tokens` | Original input length, unchanged during generation |
| `num_tokens` | Current length including tokens already sampled |
| `num_cached_tokens` | Progress used by the scheduler to skip previously handled work |
| `num_scheduled_tokens` | Positions assigned to the current step |

A five-token prompt followed by two sampled tokens has length seven and completion length two. The last sampled token becomes an input on the next decode step. The scheduler's counters alone do not prove that the GPU has already materialized KV for every sampled token.

## Who changes the state?

![Sequence fields used by the scheduler, block manager and runner](/media/posts/vLLM/Attachments/Sequence.png)

The sequence starts in `WAITING`. The scheduler chooses a chunk and eventually moves it to `RUNNING`. Preemption can return it to the waiting queue without deleting its token history. An end-of-sequence token, unless ignored, or the output limit moves it to `FINISHED`.

The block table contains physical IDs. It does not contain the tensors themselves. Given a block size of 256, position 260 belongs to logical block 1 at offset 4. The block manager fills the table, and the runner uses it to address GPU storage. The sequence and allocator must agree on block size. The temperature, token limit and EOS setting travel with the request even when its batch changes.

## Related reading

- [sequence.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/sequence.py)
- [Nano-vLLM, Part 3 — Scheduling Prefill and Decode](/blog/vllm/nano-vllm-scheduler/)
- [Nano-vLLM, Part 4 — Tracking KV Blocks](/blog/vllm/nano-vllm-blockmanager/)
