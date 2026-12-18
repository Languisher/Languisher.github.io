---
url: /blog/agent-infra/agent-infra-main/
title: How an LLM Agent Uses Models and Tools
content_lang: en
date: '2026-06-10T14:17:49.850Z'
author: Nan Lin
draft: false
tags:
- Agent-Infra
categories:
- agent-infra
show_toc: true
aliases:
- /posts/agent-infra-main/
- /en/posts/agent-infra-main/
abbrlink: agent-infra-main
description: An agent can make several model calls to complete one user task.
---

An agent can make several model calls to complete one user task. Between calls, it can read files, query a database, run a test, or wait for another service. The conversation, tool outputs, and intermediate decisions form state that the next call may need.

## A workflow as a graph

A model node consumes a prompt and generates a response. Prefill, decoding, batching, and key-value (KV) storage determine much of its GPU cost. A tool node might instead occupy a CPU core, a database connection, or a network request. An edge means a downstream step needs a result from an earlier step.

![Model calls and tools depend on different resources.](/media/posts/agent-infra/Attachments/agent-workflow-explained.png)

Independent branches can overlap. A test failure might trigger a log query that a passing test would skip. Unrolling a completed trace gives a graph of actual invocations. The program itself can contain loops whose lengths are unknown at admission.

![One execution path through a tool-using workflow.](/media/posts/agent-infra/paper-reading/Attachments/agent-workflow-example.png)

## The ReAct loop

1. Given the task and observations so far, the model chooses a next step, such as inspecting a failing test.
2. The runtime validates and dispatches the requested tool with its arguments.
3. The runtime adds the observation to the context. The next model call can use it, choose another action, or finish.

![An action changes the information available to the following model call.](/media/posts/agent-infra/Attachments/react-agent-explained.png)

The GPU can serve other work while the tool runs. On return, the next prompt often shares a long prefix with the preceding call. Retaining that prefix saves work but occupies memory during an uncertain wait. This is one of the central tradeoffs in [agent scheduling](/blog/agent-infra/agent-serving/).

## Related reading

- [Halo and Batch Scheduling for Agent Workflows](/posts/2601-halo/)
- [Continuum and KV Cache Lifetimes Between Agent Turns](/posts/2511-continuum/)
