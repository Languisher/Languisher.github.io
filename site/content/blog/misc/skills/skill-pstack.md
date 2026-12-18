---
content_lang: en
title: "Skill: pstack"
subtitle: ""
date: 2026-12-08
author: ""
draft: false
description: "A guide to choosing pstack commands for debugging, design, tests, and review in Cursor and Claude Code."
tldr: ""
categories: []
tags:
  - skill
show_toc: true
---

[pstack](https://github.com/cursor/plugins/tree/main/pstack) is a collection of engineering workflows that poteto published in Cursor's plugin repository. Its main entry point, `/poteto-mode`, selects a workflow for the task. For a bug report, that can mean reproducing the failure, isolating the cause, writing a regression test, and checking the fix.

The principle behind pstack is to make the work of one agent verifiable before running several in parallel. For example, if two agents propose different optimizations, both need the same workload and correctness checks. Otherwise, a faster benchmark can hide a change in behavior.

## Choosing a command

The commands below use Cursor's syntax. You can invoke individual skills when you already know which part of the task needs attention.

| Command | When to use it |
| --- | --- |
| `/setup-pstack` | Choose which available models handle different roles. |
| `/poteto-mode` | Let the agent select a workflow for a task that spans several steps. |
| `/how` | Trace how an implementation works at runtime. |
| `/why` | Investigate why a design changed or a regression appeared. |
| `/architect` | Work out interfaces, types, and module boundaries before implementation. |
| `/arena` | Compare independent attempts at the same task and combine the strongest parts. |
| `/swarm` | Coordinate parallel workers and collect their findings. |
| `/interrogate` | Ask reviewers to challenge a change and check suspected failures. |
| `/tdd` | Reproduce a bug with a failing test before changing the implementation. |
| `/unslop` | Edit prose to remove filler and vague claims. |
| `/automate-me` | Draft a personal workflow from patterns in previous work. |

## Example prompts

For a key-value cache bug, start with the behavior you want to understand.

```text
/how Follow a cache entry from insertion to eviction. Which component
owns the reference count, and when can it release the last block?
```

Once you can describe the failure, give the agent an observable condition for success.

```text
/poteto-mode Reproduce the eviction of a block that a second request
still holds. Add a regression test, fix the cause, and rerun the test.

/interrogate Review the patch. Can two requests release the same
block twice? Check cancellation as well as normal completion.
```

For a performance change, specify what the comparison must hold constant.

```text
/architect Sketch an interface for batching requests with different
sequence lengths. Show the caller and the ownership of each buffer.

/poteto-mode Benchmark the kernel before and after the change on
the same GPU with identical inputs. Report latency by input shape
and compare both outputs against the same reference.
```

## Differences between clients

Cursor users can pair `/poteto-mode` with `/loop` for repeated checks. Give the loop a stopping condition, such as a passing regression test or a fixed number of attempts.

Claude Code prefixes plugin commands with the plugin name, so the entry point is `/pstack:poteto-mode`. Some steps depend on Cursor services. See the [Claude Code adapter](https://github.com/cursor/plugins/blob/main/pstack/docs/harness/claude-code.md) for command mappings and client-specific limitations. The available models and delegation options depend on the installation.
