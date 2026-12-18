---
url: /blog/vllm/nano-vllm-model-runner/
title: Nano-vLLM, Part 5 — From Sequences to GPU Inputs
content_lang: en
date: '2026-05-04T22:22:35.000Z'
author: Nan Lin
draft: false
tags:
- Nano-vLLM
- LLM-Infra
categories:
- llm-inference-platform
- ai-infra
show_toc: true
aliases:
- /posts/nano-vllm-model-runner/
- /en/posts/nano-vllm-model-runner/
abbrlink: nano-vllm-model-runner
description: The scheduler hands the runner a list of Python objects.
---

The scheduler hands the runner a list of Python objects. Attention kernels need packed token IDs, positions, cache addresses and precise sequence boundaries. This is the part of the engine where those representations meet.

![The runner executes the work chosen by the scheduler](/media/posts/vLLM/Attachments/LLMEngine.png)

These excerpts follow [ModelRunner at revision 812eb1c](https://github.com/GeeeekExplorer/nano-vllm/blob/812eb1c1e434576c0b7ae64d2cefb937aa80399d/nanovllm/engine/model_runner.py). Constants and class names belong to this version.

## Building the execution environment

```python
dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
torch.cuda.set_device(rank)
torch.set_default_dtype(hf_config.torch_dtype)
torch.set_default_device("cuda")
self.model = Qwen3ForCausalLM(hf_config)
load_model(self.model, config.model)
```

Each rank joins the process group, selects its device, establishes the default precision and loads the model. The localhost rendezvous and local rank mapping here describe a single machine.

### Measuring available cache space

```python
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
self.run(seqs, True)
torch.cuda.empty_cache()
```

A warmup run exercises the model with representative inputs. Resetting peak statistics makes the temporary allocation peak measurable. Emptying the allocator cache can release unused cached memory. It cannot release live tensors.

```python
block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.torch_dtype.itemsize
config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
```

The leading two counts keys and values. The remaining factors count layers, positions per block, local KV heads, dimensions per head and bytes per element. The budget subtracts existing use and the incremental peak above current allocation. Dividing by block size rounds down to a whole number of blocks.

```python
self.kv_cache = torch.empty(
    2,
    hf_config.num_hidden_layers,
    config.num_kvcache_blocks,
    self.block_size,
    num_kv_heads,
    head_dim
)
```

The six axes are

```text
[key/value, layer_id, block_id, token_offset_in_block, kv_head, head_dim]
```

Each attention layer receives views into the storage for that layer. The block manager can now work entirely with integer identifiers.

## How rank zero coordinates other ranks

The controlling rank creates a shared memory region.

```python
self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
```

Other ranks attach to it and enter their command loop.

```python
self.shm = SharedMemory(name="nanovllm")
self.loop()
```

The event indicates that a command is waiting. The first four bytes encode the length of the serialized method name and arguments.

```python
self.event.wait()
n = int.from_bytes(self.shm.buf[0:4], "little")
method_name, *args = pickle.loads(self.shm.buf[4:n+4])
self.event.clear()
```

Rank zero publishes the call and also invokes the method locally.

```python
def call(self, method_name, *args):
    if self.world_size > 1 and self.rank == 0:
        self.write_shm(method_name, *args)
    method = getattr(self, method_name, None)
    return method(*args)
```

Shared memory carries control messages between trusted local processes. Tensor-parallel communication inside the model happens through distributed operations. All ranks must agree on the order of those operations.

## One forward pass

```python
def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int] | None:
    input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
    temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
    logits = self.run_model(input_ids, positions, is_prefill)
    token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
    reset_context()
    return token_ids
```

`run` prepares the input, sets up sampling on rank zero, evaluates the model and clears the per-step context. The model's visible call is remarkably short.

```python
self.model(input_ids, positions)
```

The extra attention arguments travel through the context installed by the preparation methods.

## Packing prefill

A prefix hit and a partial prompt both change which input rows are new. The scheduled endpoint matters. Taking the entire remaining suffix here would defeat chunking.

```python
start = min(seq.num_cached_tokens, len(seq) - 1)
end = start + seq.num_scheduled_tokens
input_ids.extend(seq[start:end])
positions.extend(range(start, end))
cu_seqlens_q.append(cu_seqlens_q[-1] + end - start)
cu_seqlens_k.append(cu_seqlens_k[-1] + len(seq))
```

The cumulative arrays begin at zero. For two full prompt passes of lengths four and six, with the first two positions of the second already cached, query boundaries are `[0, 4, 8]` and key boundaries are `[0, 4, 10]`. Adjacent differences recover lengths. The runner also records the longest query and key spans for kernel setup.

The following test triggers preparation of block tables in this revision.

```python
cu_seqlens_k[-1] > cu_seqlens_q[-1]
```

For a chunk ending before the end of the sequence, the logical sequence length can exceed the valid KV extent. In a port, verify the backend's length and causal-mask convention before using this code for partial prompts. A table entry by itself does not make an unwritten key valid.

### Mapping the new rows

For each scheduled position, divide by the block size to obtain a logical block and an offset. Only the scheduled part of the first and last blocks should receive writes. The source loops over blocks. An equivalent position-wise calculation is

```python
for pos in range(start, end):
    logical, offset = divmod(pos, self.block_size)
    slot_mapping.append(seq.block_table[logical] * self.block_size + offset)
```

With block size four and physical IDs `[7, 2]`, positions 3, 4 and 5 write to slots 31, 8 and 9. Reads use the table to find historical positions. Writes use these flattened slots.

Create the arrays in pinned host memory and request nonblocking transfers.

```python
input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
```

Once the tensors are ready, install the prefill metadata.

```python
set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
```

## Preparing decode

Each active sequence contributes its most recently sampled token. Its position is zero-based, whereas the new context length counts positions.

```python
input_ids.append(seq.last_token)
positions.append(len(seq) - 1)
context_lens.append(len(seq))
```

The final block may be only partly occupied. Its last valid offset determines the write slot.

```python
slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
```

```python
set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
```

The block tables are padded to a common width for batching. The context lengths determine how much of each table is meaningful.

## Eager execution and CUDA Graphs

For prefill, forced eager execution or inputs above the captured size limit, the runner takes the ordinary path.

```python
hidden = self.model(input_ids, positions)
logits = self.model.compute_logits(hidden)
```

For eligible decode batches it chooses the smallest captured batch size large enough for the current inputs.

```python
graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
```

The graph uses stable buffer addresses. Copy the live rows into those buffers and mark unused slots and context lengths as inactive before replay.

```python
graph_vars["slot_mapping"].fill_(-1)
graph_vars["context_lens"].zero_()
graph_vars["input_ids"][:bs] = input_ids
graph_vars["positions"][:bs] = positions
graph_vars["slot_mapping"][:bs] = context.slot_mapping
graph_vars["context_lens"][:bs] = context.context_lens
graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
graph.replay()
logits = self.model.compute_logits(graph_vars["outputs"][:bs])
```

Only the live rows produce logits. Replaying a captured sequence of operations reduces repeated CPU launch work. Dynamic prompt shapes and variable cache hits make a small set of reusable captures harder to choose for prefill.

## Returning tokens

```python
token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
```

Only rank zero prepares temperatures and returns sampled IDs to the engine. Every rank clears the context.

```python
reset_context()
```

The next step may have entirely different slot mappings and sequence lengths. Treat the metadata as belonging to one forward pass.

## Related reading

- [Nano-vLLM, Part 1 — Following the Generation Loop](/blog/vllm/nano-vllm-engine/)
