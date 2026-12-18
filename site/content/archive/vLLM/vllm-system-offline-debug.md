---
url: /blog/vllm/vllm-system-offline-debug/
title: Debugging Offline Inference in vLLM V1
content_lang: en
date: '2026-05-19T22:27:48.000Z'
author: Nan Lin
draft: false
tags:
- vLLM
categories:
- llm-inference-platform
- ai-infra
show_toc: true
aliases:
- /posts/vllm-system-offline-debug/
- /en/posts/vllm-system-offline-debug/
abbrlink: vllm-system-offline-debug
description: The offline example boils down to two calls.
---

The [offline example](https://github.com/Languisher/vllm-260519/blob/main/examples/basic/offline_inference/basic.py) boils down to two calls. Construct `LLM`, then call `llm.generate(prompts, sampling_params)`. I followed both calls in [vllm-260519](https://github.com/Languisher/vllm-260519). The source links below point to revision `d247a93`, so the line numbers and class choices describe that run.

## Draw the process boundary first

![The frontend and the engine core run in different processes](/media/posts/vLLM/Attachments/vLLM-v1-Offline-Inference.png)

The frontend holds `LLM` and `LLMEngine`. The core process owns scheduling and execution. They use [ZeroMQ](/blog/communication/python-zmq/) for cross-process messages. The process manager starts and monitors children. Its connection to a child in the diagram represents lifecycle management, separate from the path a prompt takes.

## Initialization

### Entering LLM

![The offline example constructs LLM before calling generate](/media/posts/vLLM/Attachments/vLLM-Basics-1.png)

![Entering the LLM constructor](/media/posts/vLLM/Attachments/vLLM-Basics-2.png)

![The constructor collects model and runtime options into EngineArgs](/media/posts/vLLM/Attachments/vLLM-Basics-3.png)

The call that looks like a single constructor creates the engine configuration, selects an executor and prepares a runtime capable of accepting requests. To see the choices in this run I followed `LLMEngine.from_engine_args`.

### LLMEngine

![The factory selects UniProcExecutor for this model configuration](/media/posts/vLLM/Attachments/vLLM-Basics-4.png)

![Entering LLMEngine initialization](/media/posts/vLLM/Attachments/vLLM-Basics-5.png)

![The client factory receives multiprocessing enabled and asyncio disabled](/media/posts/vLLM/Attachments/vLLM-Basics-6.png)

I track four fields here.

- `renderer` handles the input representation, including chat templates where applicable.
- `input_processor` turns a prompt and parameters into an internal request.
- `output_processor` keeps request state, handles detokenization and stop conditions, and builds generation or pooling results.
- `engine_core` is the client returned by `EngineCoreClient.make_client`. To reach the actual scheduler from here I need to cross a process boundary.

### SyncMPClient

![Selecting the synchronous multiprocess client](/media/posts/vLLM/Attachments/vLLM-Basics-7.png)

![SyncMPClient delegates initialization to MPClient](/media/posts/vLLM/Attachments/vLLM-Basics-8.png)

![MPClient prepares the endpoints and process environment](/media/posts/vLLM/Attachments/vLLM-Basics-9.png)

With an in-process client, methods can call the local core directly. This run uses the synchronous multiprocess path. A synchronous API describes what the caller sees. The child process has its own loop.

![The frontend creates input and output sockets](/media/posts/vLLM/Attachments/vLLM-Basics-10.png)

![The client passes endpoint addresses to the core launcher](/media/posts/vLLM/Attachments/vLLM-Basics-11.png)

The frontend binds a **ROUTER** input socket to send requests, aborts and utility operations to specific engine identities. Each core connects on its side of that channel. For results the frontend uses **PULL** and each backend uses **PUSH**. Several cores can produce messages on the same return path.

The launcher passes addresses between processes. Each process creates its own context and sockets. Sending an address across this boundary does not share the Python socket object.

### CoreEngineProcManager

![Entering launch_core_engines](/media/posts/vLLM/Attachments/vLLM-Basics-12.png)

![Creating the core process manager](/media/posts/vLLM/Attachments/vLLM-Basics-15.png)

![Building the launch configuration for the child process](/media/posts/vLLM/Attachments/vLLM-Basics-16.png)

![The child entry point is run_engine_core](/media/posts/vLLM/Attachments/vLLM-Basics-17.png)

`launch_core_engines` is a helper outside the client class. The client retains the resulting manager so that startup, monitoring and cleanup have an owner. Multiple data-parallel replicas can require multiple cores. Increasing tensor parallelism can instead change how many workers cooperate inside a core.

### Switching to the child process

![The debugger switches to the new core process](/media/posts/vLLM/Attachments/vLLM-Basics-18.png)

![The child reads its configuration and constructs EngineCoreProc](/media/posts/vLLM/Attachments/vLLM-Basics-19.png)

A breakpoint left in the frontend will miss the next part of initialization. In the child, the core process sets up a local `input_queue` and `output_queue`. A receiving thread writes the first queue, and the engine loop drains it. The loop writes the second queue, and a sending thread drains it.

![The core process sets up its local queues](/media/posts/vLLM/Attachments/vLLM-Basics-20.png)

![Entering the inherited EngineCore initializer](/media/posts/vLLM/Attachments/vLLM-Basics-21.png)

The process subclass supplies the transport and loop around the underlying core logic. The core initializes the executor, which prepares model execution and provides the information needed to size the cache.

### Executor and worker

![Selecting the configured executor class](/media/posts/vLLM/Attachments/vLLM-Basics-22.png)

![Initializing the local worker through UniProcExecutor](/media/posts/vLLM/Attachments/vLLM-Basics-23.png)

![The worker prepares its device and loads the model](/media/posts/vLLM/Attachments/vLLM-Basics-29.png)

The executor coordinates work. The worker owns device-specific state and uses a runner to execute the model. In this run there is a single local worker in the backend process. That is compatible with a separate frontend.

Data parallelism commonly replicates the core and its worker group for different request streams. Tensor and pipeline parallelism divide one model execution across workers. Expert-parallel groups can span other parallel dimensions, so inspect the actual process groups before inferring placement from a rank number.

### Scheduler and communication threads

![The core prepares scheduler configuration](/media/posts/vLLM/Attachments/vLLM-Basics-24.png)

![Choosing the scheduler implementation](/media/posts/vLLM/Attachments/vLLM-Basics-25.png)

![The debugger shows an AsyncScheduler instance](/media/posts/vLLM/Attachments/vLLM-Basics-26.png)

The selected scheduler is `AsyncScheduler` even though the frontend client is synchronous. Those choices govern different parts of execution.

![The input and output threads handle their respective socket loops](/media/posts/vLLM/Attachments/vLLM-Basics-27.png)

The backend is ready to receive work. From here I trace one request ID through the three queues and the two socket directions.

## Following generate through 15 steps

![Entering the generation call after initialization](/media/posts/vLLM/Attachments/vLLM-Basics-28.png)

![Request submission, backend execution and output collection](/media/posts/vLLM/Attachments/vLLM-v1-Offline-Workflow.png)

### Submitting requests

```text
LLM.generate
  -> _run_completion
  -> _add_completion_requests
  -> _render_and_add_requests
  -> _add_request
  -> LLMEngine.add_request
  -> SyncMPClient.add_request
  -> input socket
```

1. [`generate`](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/entrypoints/llm.py#L425-L493) enters [`_run_completion`](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/entrypoints/llm.py#L1064-L1085). The latter [submits the prompts](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/entrypoints/llm.py#L1017-L1062) and then [runs the collection loop](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/entrypoints/llm.py#L1258-L1318). Submission creates a separate request for each prompt.
2. [`_render_and_add_requests`](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/entrypoints/llm.py#L1213-L1237) prepares each input and calls [`_add_request`](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/entrypoints/llm.py#L1239-L1256). Step into [`LLMEngine.add_request`](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/llm_engine.py#L218-L294) to see where the engine takes ownership.
3. The [input processor](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/llm_engine.py#L245-L257) validates and converts the input to an `EngineCoreRequest`. Record the request ID here. The original prompt string may no longer be present later in the trace.
4. The frontend [registers output state](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/llm_engine.py#L272-L275) before it [sends the request](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/llm_engine.py#L276-L278). The registration gives later token updates a destination.
5. [`SyncMPClient.add_request`](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core_client.py#L815-L818) delegates to [`_send_input`](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core_client.py#L791-L806). The [multipart send](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core_client.py#L797-L804) includes the engine identity, operation and serialized payload. Sending it does not wait for generation to finish.

### Executing a step

```text
core input socket -> input_queue -> main loop
  -> scheduler.add_request
  -> schedule -> execute_model -> update request state
  -> output_queue -> core output socket
```

6. In [`EngineCoreProc`](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L796-L909), the [input thread](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L1396-L1489) receives and decodes the message. The [output thread](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L1491-L1562) and [main loop](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L1174-L1179) have separate responsibilities. The input handler [enqueues the operation](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L1487-L1489). A nonblocking queue insertion can fail immediately if a bounded queue is full.
7. The main loop [drains input](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L1181-L1208) and [dispatches each operation](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L1267-L1307). An add reaches [the core's admission method](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L329-L361) and then [the scheduler](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L360). The socket thread does not choose the batch.
8. The loop [advances the engine](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L1210-L1229). In the ordinary [`EngineCore.step` path](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L391-L424), the [scheduler](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L398-L399) returns requests, token counts and cache changes. The schedule can mix prompt and decode work. An asynchronous or queued configuration can select a different step function.
9. The [executor](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L399-L400) dispatches the selected work. Once results are available, the core reconciles generated tokens with request state, checks completion and releases finished resources. A step may yield partial results for multiple requests.
10. The loop [places results on the output queue](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L1214-L1217). These are core-level results, still awaiting frontend output processing.

### Collecting the result

```text
backend output_queue -> PUSH -> PULL -> frontend receiver
  -> outputs_queue -> SyncMPClient.get_output
  -> LLMEngine.step -> output processor -> LLM._run_engine
```

11. The backend sender [waits for an output](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L1529-L1531) and [sends the serialized result](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core.py#L1556-L1559) to the frontend. The queue decouples engine progress from transport.
12. The frontend's [receiver loop](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core_client.py#L745-L775) decodes the message and [puts it into `outputs_queue`](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core_client.py#L763-L768). Notice the extra **s**. The backend's `output_queue` and the client's `outputs_queue` are separate queues in separate processes.
13. In the collection loop, [`LLMEngine.step`](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/llm_engine.py#L296-L337) [asks its client for output](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/llm_engine.py#L303-L305). In this multiprocess path that call consumes work produced by the backend loop.
14. [`SyncMPClient.get_output`](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core_client.py#L783-L790) can [block on the local queue](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/v1/engine/core_client.py#L783-L786). Once a result arrives, the output processor detokenizes, updates completion state, checks stopping rules and builds the caller-facing `RequestOutput`.
15. [`_run_engine`](https://github.com/Languisher/vllm-260519/blob/d247a931cc25e7253feccbd6260d48216ff5c081/vllm/entrypoints/llm.py#L1281-L1318) continues while unfinished requests remain. It collects completed outputs and restores input order before returning them. A later prompt can finish first without changing the order of the returned list.

When a call appears stuck, the request ID tells me which boundary to inspect. A request missing from the scheduler points back toward admission or input transport. A completed request missing from the caller points toward the output thread, the client queue or the output processor.

## Related reading

- [vLLM First SF Meetup Slides (Public)](https://docs.google.com/presentation/d/1QL-XPFXiFpDBh86DbEegFXBXFXjix4v032GhShbKf3s/edit?slide=id.g24ad94a0065_0_189#slide=id.g24ad94a0065_0_189)
- [An illustrated overview of vLLM V1](https://zhuanlan.zhihu.com/p/1900126076279160869) (in Chinese)
- [Tracing the vLLM V1 source in a debugger](https://blog.csdn.net/goodgood_UP/article/details/148114998) (in Chinese)
