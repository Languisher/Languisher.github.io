---
url: /blog/vllm/nano-vllm-scheduler/
title: Nano-vLLM, Part 3 — Scheduling Prefill and Decode
content_lang: en
date: '2026-04-21T20:43:31.000Z'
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
- /posts/nano-vllm-scheduler/
- /en/posts/nano-vllm-scheduler/
lastmod: '2026-04-23T13:09:40.000Z'
abbrlink: nano-vllm-scheduler
description: Each call to the engine's step method asks the scheduler two questions.
---

Each call to the engine's step method asks the scheduler two questions. Which sequences can run now, and how many positions should each compute?

![The scheduler owns both queues shown in the engine loop](/media/posts/vLLM/Attachments/LLMEngine.png)

## Initial state and admission

```python
class Scheduler:
    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
```

There are two limits. `max_num_seqs` bounds the number of selected sequences and `max_num_batched_tokens` limits the prefill token budget in this snapshot. The block manager adds a third constraint, available KV space.

```python
class Scheduler:
    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)
```

Admission appends to the waiting queue. A temporarily empty running queue does not mean generation has finished. Both queues must drain.

## Reading schedule

![Prefill selection, decode selection and preemption](/media/posts/vLLM/Attachments/Scheduler.schedule.png)

```python
class Scheduler:
    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]

            num_tokens = max(seq.num_tokens - seq.num_cached_tokens, 1)
            remaining = self.max_num_batched_tokens - num_batched_tokens

            if remaining == 0 or (not seq.block_table and not self.block_manager.can_allocate(seq)):
                break
            if remaining < num_tokens and scheduled_seqs:    # only allow chunked prefill for the first seq
                break

            if not seq.block_table:
                self.block_manager.allocate(seq)

            seq.num_scheduled_tokens = min(num_tokens, remaining)
            if seq.num_scheduled_tokens == num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)
            num_batched_tokens += seq.num_scheduled_tokens

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()

            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break

            else:
                seq.num_scheduled_tokens = 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)
```

### Prefill has priority

Inspect the first waiting sequence. A cached prefix reduces the number of tokens the engine needs to process. Even a full hit requests at least one query so the runner can produce logits. Capacity and budget checks happen before the new block table is assigned.

This version allows a partial prompt only when the current selection is empty. If a second request would exceed the remaining budget, it waits. A partial first request stays at the head of the queue. Once the last chunk is selected the scheduler moves the sequence to the running queue.

A nonempty prefill selection returns immediately. Continuous membership changes are possible even though this implementation keeps prefill and decode in separate calls. A steady stream of prompts can therefore delay decoding.

### Decode and preemption

With no prefill batch, remove a running sequence from the front. If it needs another block and none is available, preempt from the back to release blocks. If no other victim remains, the current sequence can also be preempted. Python's `while … else` runs the append path only if the loop ended without a `break`.

Preemption releases the table and puts the request at the front of the waiting queue. Its token history survives. Selected sequences are restored with `extendleft(reversed(...))` to preserve their order. The assertion assumes at least one sequence can make progress. An input that can never fit needs separate admission handling.

## Postprocessing

```python
class Scheduler:
    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):

            if is_prefill:
                seq.num_cached_tokens = min(seq.num_cached_tokens + seq.num_scheduled_tokens, seq.num_tokens)

                if seq.num_cached_tokens < seq.num_tokens or seq.num_completion_tokens > 0:
                    seq.num_scheduled_tokens = 0
                    continue

            seq.append_token(token_id)
            seq.num_cached_tokens += 1
            seq.num_scheduled_tokens = 0

            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:

                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
```

A partial chunk advances the processed prefix without accepting a sampled token. In this revision a re-prefill of an already generated sequence also skips the ordinary append branch. For normal completion the scheduler appends the token, resets the step count, checks EOS and maximum output length, and frees the blocks of finished sequences.

## Three sequences over time

![State of three requests after successive forward passes](/media/posts/vLLM/Attachments/SchedulerSimulate.png)

For a smaller numerical trace, assume a prompt budget of eight, sufficient cache, no prefix hits and prompt lengths 6, 4 and 11. The first step takes only the six-token prompt because the second does not fit. The second takes four. The next two take eight and three positions of the last prompt. If all three still need output, the following decode step advances all three by one position. This example makes the cost of the early prefill return visible.

## Related reading

- [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)
- [`LLMEngine.generate()` API](https://github.com/GeeeekExplorer/nano-vllm/blob/812eb1c1e434576c0b7ae64d2cefb937aa80399d/nanovllm/engine/llm_engine.py#L60)
- [Nano-vLLM, Part 1 — Following the Generation Loop](/blog/vllm/nano-vllm-engine/)
- [`class Scheduler`](https://github.com/GeeeekExplorer/nano-vllm/blob/812eb1c1e434576c0b7ae64d2cefb937aa80399d/nanovllm/engine/scheduler.py#L8)
- [Nano-vLLM, Part 4 — Tracking KV Blocks](/blog/vllm/nano-vllm-blockmanager/)
- [`Scheduler.schedule()`](https://github.com/GeeeekExplorer/nano-vllm/blob/812eb1c1e434576c0b7ae64d2cefb937aa80399d/nanovllm/engine/scheduler.py#L24)
- [`Scheduler.postprocess()`](https://github.com/GeeeekExplorer/nano-vllm/blob/812eb1c1e434576c0b7ae64d2cefb937aa80399d/nanovllm/engine/scheduler.py#L71)
- [Chunked Prefill](/blog/llm-infra/chunked-prefill/)
