---
url: /blog/multi-round-chatbot/multi-turn-inference/
title: What Happens to the KV Cache Between Turns?
content_lang: en
date: '2026-07-14T09:14:44.048Z'
author: Nan Lin
draft: false
tags:
- Multi-turn Inference
categories: []
show_toc: true
aliases:
- /posts/multi-round-chatbot/多轮对话论文整理/
- /en/posts/multi-round-chatbot/多轮对话论文整理/
description: A session can span many requests.
---

A session can span many requests. A chatbot pauses while its user reads. An agent pauses while a tool runs. In either case the model may need nearly the entire old context when work resumes, but the GPU could use that memory in the meantime.

![Model calls separated by tools and other work](/media/posts/multi-round-chatbot/Attachments/AMPD_Intro.png)

![A conversation as a sequence of requests with growing history](/media/posts/multi-round-chatbot/Attachments/Pensieve-multi-turn-conversation-example.png)

I read the following papers with three questions in mind. Where is the state during the pause? Who runs the next prefill? How much work lies between the next arrival and the first new output token?

## Tangram

[Tangram, v2](https://arxiv.org/abs/2606.06302v2), Sections 4.1–4.3, looks at a mismatch between compression and physical allocation. If one head retains nearly all its tokens and its neighbor retains very few, a page spanning both may remain allocated because the first head still needs it. Counting discarded tokens overstates the memory saved.

Tangram reserves budgets, groups heads with similar retention requirements and manages pages at head-group granularity. Smaller groups can reclaim space more precisely but multiply the number of tables. Vectorized updates reduce the bookkeeping cost. The attention kernel must also divide work according to the different amounts of retained history. Equal numbers of heads can imply unequal amounts of computation.

## SwiftCache

[SwiftCache, v1](https://arxiv.org/abs/2606.16135v1), Sections 3.1–3.4, asks what happens when different models on one machine experience different demand. A worker can borrow unused cache space on a peer GPU. When the request returns, layer-wise transfers overlap with computation. A shared allocation unit helps workers with different model layouts coordinate borrowing and reclamation.

The resource being shared is **space**. A request still needs the KV tensors produced by the appropriate model. This makes the paper most useful for studying a multi-model server with uneven memory pressure.

## PPD

[Not All Prefills Are Equal, v2](https://arxiv.org/abs/2603.13358v2), Sections 4–5 and Algorithm 1, separates full prefill from append prefill. The first turn has no prior session state. Later turns add a suffix to a history that the decode worker helped create.

![Full prefill, append prefill and decode follow different data paths](/media/posts/multi-round-chatbot/Attachments/PPD.png)

### The cost of returning to prefill

In a conventional one-way handoff, the prefill worker sends prompt KV to the decode worker. Decode then adds the answer. A new turn needs both parts. Sending the next prompt back to the original prefill worker can require restoring missing history, recomputing it or transferring it from decode.

If the decode worker has retained the session, it can project the new suffix and attend to the old keys in place. The amount of new projection and MLP work depends on the suffix length. Reading a long prefix can still be expensive. Running that work on decode can delay other streams, especially when the suffix is long.

### Choosing where to run an append

![How first-token and per-token latency change with append placement](/media/posts/multi-round-chatbot/Attachments/PPD-Experiment.png)

Let $x$ denote the fraction of later appends sent to decode. The two endpoints send everything to prefill or everything to decode. The paper measures TTFT and TPOT at both endpoints for a grid of workload conditions. The operator's weights determine which endpoint wins in each cell.

At runtime the router finds a nearby cell using accumulated context length, the input/output ratio and request rate. The first turn always uses full prefill. The online decision is a table lookup. The comparison answers a routing question for a profiled deployment. Selecting the number of instances in each pool requires additional capacity planning.

## AMPD

[Efficient Multi-round LLM Inference over Disaggregated Serving, v2](https://arxiv.org/abs/2602.14516v2), Sections 4–6, considers incremental prefill after a tool returns. The new input may be short, but a decoder that is already missing its deadlines has little room to process it.

![Routing around both prefill and decode deadlines](/media/posts/multi-round-chatbot/Attachments/AMPD.png)

### Which deadline is at risk?

A local append avoids a round trip and relieves the prefill queue. Other streams on the same worker may wait longer for their next token. A remote append protects the decoder but incurs queueing and state transfers. AMPD examines the time left before the first-token and inter-token objectives are violated. Under pressure it compares predicted queueing, execution and transfer costs.

### Four decisions at different time scales

1. **Deployment.** Use offline measurements of the model and expected multi-round traffic to compare replica counts and parallel layouts. A workload with many returning sessions can place different demands on the two pools.
2. **Routing.** When each tool result arrives, use recent latency measurements and the state of the candidate workers. Sessions with similar histories need not receive the same decision at different loads.
3. **Queue order.** Examine a small window at the head of the prefill queue. Select an ordering intended to meet more first-token deadlines and bound the number of times a request can be deferred.
4. **Transfer.** When a remote append is ready to execute, the prefill worker reads the history it needs. It returns newly produced state to the decoder. Delaying the read avoids occupying prefill memory for an entire queueing interval.

The implementation uses Redis for shared coordination and NIXL for transfers. The timing of a transfer matters even when its size is unchanged.

## LAPS

[LAPS, MLSys 2026 proceedings PDF](https://proceedings.mlsys.org/paper_files/paper/2026/file/bbb7506579431a85861a05fff048d3e1-Paper-Conference.pdf), Section 3 and Algorithms 1–2, studies interference **within** prefill. Returning sessions repeatedly add short inputs, while new sessions may arrive with thousands of tokens.

![Long and short prefills use separate queues](/media/posts/multi-round-chatbot/Attachments/LAPS.png)

### Separate the shapes

A long prompt may already occupy the GPU efficiently. A short append can spend a disproportionate amount of time launching kernels. When the two share a batch, the short request may wait for a long forward pass. The length classifier separates them using a boundary calibrated to the workload.

On a single instance the scheduler can alternate between classes while keeping one execution interval homogeneous. With several instances it can assign different workers to each class. Both arrangements preserve the opportunity to specialize short prefill.

### When should a short batch run?

The short path groups compatible shapes and pads to a limited set of CUDA Graph buckets. A larger bucket may waste computation. Capturing every possible shape costs memory. Waiting for more arrivals can fill a bucket and save launches, but adds time before the first token.

The adaptive wait-depth policy compares the time needed to assemble a more efficient batch with the time left before a queued request risks missing its deadline. Dispatch when the safe window closes or a waiting limit is reached. Without explicit deadlines the scheduler can give more weight to filling the batch.

### Changing the pool sizes

A fixed split leaves capacity stranded when the traffic mix changes. The controller monitors demand and service pressure in both pools. A sustained imbalance can move an instance toward the busier class. Thresholds and a cooldown limit repeated switches when the two estimates are close.

## Bidaw

[Bidaw, FAST 2026](https://www.usenix.org/system/files/fast26-hu-shipeng.pdf), Sections 3.2–3.3 and 4, connects request scheduling to a two-tier KV store. DRAM serves as the fast tier and SSD provides capacity. An SSD miss ahead of a DRAM hit can leave a GPU waiting even though another request is ready.

![Storage location controls readiness while response history informs eviction](/media/posts/multi-round-chatbot/Attachments/Bidaw.png)

### Two queues

A DRAM hit enters the ready queue. An SSD-resident request enters the preparing queue and starts the necessary I/O. Once ready, it regains its original arrival time for compute scheduling. Otherwise a request that already waited for storage would go to the back of the line again.

The preparing queue can use KV size to estimate how much work a read entails. Serving small reads first reduces some blocking but can starve large requests. Age and the cost of the transfer both matter.

### Estimating the value of keeping a session

A long reply can mean a long pause while the user reads. Recency alone treats that silence like a loss of interest. Bidaw uses the preceding answer length to estimate a lower bound on weighted reuse distance, which measures intervening demand in bytes.

A history-based estimate of hit potential then helps rank eviction candidates. The ghost cache can evaluate an idealized eviction policy retrospectively because the subsequent accesses for an old trace are already known. The live scheduler still has to predict the next access. The paper also considers which history tensors justify their storage cost in saved computation.

## Krul

[Krul, v2](https://arxiv.org/abs/2507.08045v2), Sections 4–6, asks which layers can share state for **this conversation**. Adjacent layers can show similar attention patterns on one input and diverge on another.

![Selecting layer pairs and coordinating restoration](/media/posts/multi-round-chatbot/Attachments/Krul.png)

### Choosing the compressed representation

The system first identifies layers sensitive to the input. It uses attention similarity to select pairs while protecting layers for which sharing would be costly. Tracking all pairwise attention matrices would introduce substantial storage and computation. The estimator exploits the different information available during prompt processing and one-token generation, retaining statistics needed for the decision.

When the session goes idle, the system can offload the retained KV data and the sharing map. The map is part of the state needed for restoration. Compare the saved bytes against any change in output quality, since sharing representations across layers can change attention.

### Balancing loading and recomputation

On return, the host link can move stored state while the GPU recomputes other parts of the history. The faster path may finish early and wait. A layer that depends on a shared representation can also stall even if the total amount of data moved is small.

Krul uses calibrated transfer and computation rates to choose the division of work and orders the operations around layer dependencies. I would measure time until the next useful forward pass alongside compression ratio. Fewer stored bytes alone cannot predict that time.

## KVCache Cache in the Wild

[KVCache Cache in the Wild, v1](https://arxiv.org/html/2506.02634v1), Sections 3–4 and Table 2, studies production traffic from consumer and business services. Repeated prefixes occur in API calls as well as in multi-turn chat. Reuse is skewed across users and blocks, and much of it occurs within the same user's requests.

A few observations explain the eviction policy.

- Reuse time varies with the request category. A single recency ordering mixes groups that return at different rates.
- A match near the beginning of a prefix can serve many continuations. A later block generally needs its ancestors too.
- A once-popular block may stop receiving accesses. Lifetime frequency can keep it resident long after its useful period.
- The memory needed for a target hit rate depends on bytes per token, which differ substantially between multi-head and grouped-query attention.

The proposed profiler estimates reuse-time distributions by workload. The eviction score uses the fitted reuse probability, a preference for early prefix blocks and a lifespan adjustment. The exponential fit describes the measured traffic. Before adopting it elsewhere I would check the observed return-time distribution and the fraction of sessions that never return.

## SYMPHONY

[SYMPHONY, v1](https://arxiv.org/abs/2412.16434v1), Sections 3.1–3.4, considers a cluster in which the old KV state sits in memory attached to a particular node. Sending every follow-up there preserves locality but can overload that node. Waiting for a real request before moving the state puts the migration on its latency path.

An **advisory request** gives the scheduler an earlier signal. A user may start typing or a workflow may reveal which model will run after a tool finishes. The scheduler can choose a destination and begin fetching state before the full input arrives. A node manager coordinates local memory and execution.

The useful overlap is limited by the lead time of that signal. A late advisory hides little transfer time. An advisory for a request that never arrives consumes bandwidth and space. This makes signal quality an important part of a deployment test.

## InferCept

[InferCept, v2](https://arxiv.org/abs/2402.01869v2), Section 4, studies an interruption **during** generation. An external call suspends a request that already occupies cache space.

![Choosing whether to retain, move or discard interrupted state](/media/posts/multi-round-chatbot/Attachments/InferCept.png)

- **Preserve** the state on the GPU. Resumption is cheap, but memory is unavailable to other requests throughout the pause.
- **Swap** it to host memory. The GPU gets the space back after transfer. Resumption requires a return transfer.
- **Discard** it and keep the token history. This releases capacity quickly but requires more computation when generation resumes.

A short interruption favors retention if memory is available. Long pauses and large working sets change the trade-off. The system uses estimated interruption time and resource costs to choose among the options.

For swapping, pipelining and chunking spread transfers over several iterations and expose opportunities for overlap. For discarded state, chunks of recomputation can share iterations with other requests' decodes. Both techniques reduce the disruption of resumption to the rest of the batch.

## Pensieve

[Pensieve, v3](https://arxiv.org/abs/2312.05516v3), Sections 4.3–4.4, makes the conversation the unit of persistent state. A completed answer ends one request. The session history can remain useful for the next turn.

![The scheduler manages active and inactive conversations](/media/posts/multi-round-chatbot/Attachments/Pensieve.png)

### Recovering part of a conversation

The system manages GPU and CPU cache space in chunks of tokens. It prefers to evict older conversations and, within a conversation, can discard the leading portion first. Recomputing a leading token involves a shorter context than recomputing a later one.

![Recompute a missing prefix, reload a middle segment and reuse a resident suffix](/media/posts/multi-round-chatbot/Attachments/Pensieve-KV-token-context.png)

On return, a single session can have a missing prefix, a host-resident middle and a GPU-resident suffix. Start loading host blocks while recomputing missing history, then process the new user input. This requires attention that accepts multiple new queries and a noncontiguous KV layout. The cache and kernel interfaces have to support the same recovery plan.

Across these papers I would track three quantities separately for each returning session. How many token positions survive? How many bytes must move? How long until the model can produce a new token? Those numbers can move in different directions.
