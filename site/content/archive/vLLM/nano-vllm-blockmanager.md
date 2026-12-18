---
url: /blog/vllm/nano-vllm-blockmanager/
title: Nano-vLLM, Part 4 — Tracking KV Blocks
content_lang: en
date: '2026-05-04T20:27:57.000Z'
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
- /posts/nano-vllm-blockmanager/
- /en/posts/nano-vllm-blockmanager/
abbrlink: nano-vllm-blockmanager
description: The scheduler asks whether a sequence fits.
---

The scheduler asks whether a sequence fits. The block manager answers using a pool of block IDs, a free list, a set of active blocks and a hash index for reusable prefixes.

## What lives in a block?

```python
class Block:
    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []
```

`block_id` identifies a physical location. `ref_count` counts active references. The token IDs and hash describe reusable content. The GPU tensors live in the runner.

```python
class Block:
    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []
```

Resetting metadata prepares a block for its first owner. It does not zero the underlying GPU memory. The runner must write every new valid position before relying on its contents.

![From a sequence's block table to the shared block pool](/media/posts/vLLM/Attachments/BlockManager.png)

## Prefill allocation

```python
class BlockManager:
    def can_allocate(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= seq.num_blocks

    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return block

    def allocate(self, seq: Sequence):
        assert not seq.block_table
        h = -1
        cache_miss = False

        for i in range(seq.num_blocks):

            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
            block_id = self.hash_to_block_id.get(h, -1)

            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True
            if cache_miss:
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)

            else:
                seq.num_cached_tokens += self.block_size
                if block_id in self.used_block_ids:
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    block = self._allocate_block(block_id)

            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id

            seq.block_table.append(block_id)
```

1. The preliminary capacity check compares free blocks with the entire logical requirement. This is conservative when several full blocks could be shared.
2. Hash each complete group of tokens together with its preceding prefix hash. The same token group after different histories generally has different KV state.
3. On a hit, check token IDs as well. If the physical block is active, increment its count. A cached but inactive block must leave the free list.
4. The first miss sets a flag for the remaining suffix. The manager allocates fresh blocks for it even if later token IDs happen to match another request.
5. Record the physical IDs in logical order. In this implementation a partial block has the sentinel hash `-1`.

For example, with blocks of four tokens, two prompts that share their first six positions can share one complete block. Each needs its own tail when they diverge.

## Decode and the last position

![The remainder of the sequence length selects the append case](/media/posts/vLLM/Attachments/CanAppendCondition.png)

```python
class BlockManager:
    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]

        if len(seq) % self.block_size == 1:
            assert last_block.hash != -1
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)

        elif len(seq) % self.block_size == 0:
            assert last_block.hash == -1
            token_ids = seq.block(seq.num_blocks-1)
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            h = self.compute_hash(token_ids, prefix)
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id
        else:
            assert last_block.hash == -1
```

The last sampled token is already present in the sequence when the runner prepares its input. With block size four, length five therefore needs a new block. At length eight the second block has just filled and its hash can be recorded. At lengths six and seven the tail is still mutable.

The boolean in `can_append` acts as an integer, one when a new block is required and zero otherwise. The test only checks capacity. `may_append` performs the mutation.

## Releasing a sequence

```python
class BlockManager:
    def _deallocate_block(self, block_id: int) -> None:
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()
```

Walking the table backward releases suffix blocks first. A shared block stays active until its final reference is gone. A free block can still carry cached content until reused. Clearing the sequence's table and resetting its cache progress lets a preempted request return through prefill.

## Related reading

- [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)
- [block_manager.py](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/block_manager.py)
- [Prefix Caching in vLLM](/blog/llm-infra/kv-cache-memory/llm-infra-prefix-cache/)
- [Nano-vLLM, Part 3 — Scheduling Prefill and Decode](/blog/vllm/nano-vllm-scheduler/)
- [Nano-vLLM, Part 2 — The State of a Sequence](/blog/vllm/nano-vllm-sequence/)
