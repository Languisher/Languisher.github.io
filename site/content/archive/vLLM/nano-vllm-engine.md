---
url: /blog/vllm/nano-vllm-engine/
title: Nano-vLLM, Part 1 — Following the Generation Loop
content_lang: en
date: '2026-04-19T13:28:49.265Z'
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
- /posts/nano-vllm-engine/
- /en/posts/nano-vllm-engine/
lastmod: '2026-05-04T18:25:58.000Z'
abbrlink: nano-vllm-engine
description: I started at LLM.generate with two prompts.
---

I started at `LLM.generate` with two prompts. The interesting part of the call is the loop that keeps advancing unfinished requests, even when they produce answers of different lengths.

## Calling the engine

Assume the model and its tokenizer are already loaded. The chat template converts user messages into the format expected by this model. The generation prompt tells it where the assistant response starts.

```python
# example.py
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = [
    "Introduce yourself.",
    "List the prime numbers up to 100.",
]
prompts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    for prompt in prompts
]

outputs = llm.generate(prompts, sampling_params)
```

## What the engine owns

![The tokenizer, scheduler and model runner around LLMEngine](/media/posts/vLLM/Attachments/LLMEngineCOmponents.png)

The tokenizer converts text to token IDs and decodes the final output. Each prompt becomes a [Sequence](/blog/vllm/nano-vllm-sequence/). The [scheduler](/blog/vllm/nano-vllm-scheduler/) owns the waiting and running queues, and its [block manager](/blog/vllm/nano-vllm-blockmanager/) assigns cache space. The [model runner](/blog/vllm/nano-vllm-model-runner/) turns the selected sequences into tensors and executes one forward pass.

Here is a shortened version of the control flow in the linked revision. I have left out the progress display and kept the distinction between one shared set of sampling parameters and a list of per-request settings.

```python
class LLMEngine:
    def add_request(self, prompt, sampling_params):
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
        self.scheduler.add(Sequence(ids, sampling_params))

    def generate(self, prompts, sampling_params):
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        if len(prompts) != len(sampling_params):
            raise ValueError("Supply one set of parameters per prompt")
        for prompt, params in zip(prompts, sampling_params):
            self.add_request(prompt, params)

        outputs = {}
        while not self.scheduler.is_finished():
            finished, _ = self.step()
            outputs.update(finished)
        return [
            {"text": self.tokenizer.decode(outputs[i]), "token_ids": outputs[i]}
            for i in sorted(outputs)
        ]
```

Sequence IDs increase in submission order in this example. Sorting by ID restores that order when a later prompt finishes first.

## One step

![Request admission, scheduling, execution and postprocessing](/media/posts/vLLM/Attachments/LLMEngine.png)

```python
class LLMEngine:
    def step(self):
        seqs, is_prefill = self.scheduler.schedule()

        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)

        token_ids = self.model_runner.call("run", seqs, is_prefill)

        self.scheduler.postprocess(seqs, token_ids, is_prefill)

        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens
```

The scheduler returns a list and a phase flag. In this implementation a step contains prefill **or** decode. The runner receives the selected sequences through `call` so the same interface can coordinate tensor-parallel ranks. Postprocessing advances state, releases finished requests and makes their completion tokens available to the outer loop.

The sign of `num_tokens` is a local convention for the progress display. Prefill counts scheduled input tokens. Decode uses the negative of the number of sequences, since each contributes one position. No negative token count is passed to the model.

## Related reading

- [`LLMEngine.generate()` API](https://github.com/GeeeekExplorer/nano-vllm/blob/812eb1c1e434576c0b7ae64d2cefb937aa80399d/nanovllm/engine/llm_engine.py#L60)
