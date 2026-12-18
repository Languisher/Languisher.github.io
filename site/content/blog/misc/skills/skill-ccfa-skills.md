---
content_lang: en
title: "Skill: CCFA-Skills"
date: 2026-12-18
author: [Nan Lin, Codex]
draft: false
description: "A guide to choosing CCFA-Skills commands in Codex for literature searches, idea review, experiment design, and paper writing."
categories: []
tags:
  - skill
show_toc: true
---

[CCFA-Skills](https://github.com/mikubaka88/CCFA-Skills) is a collection of research workflows for computer science papers. For a task that spans several stages, `$ccf-pipeline-orchestrator` can coordinate the work. For example, a question about KV cache compression might start with a search for related work and end with an experiment that measures how much memory the serving system can reuse.

The distinction between **bytes saved** and **memory available for reuse** matters here. Suppose a server allocates the KV cache in fixed-size blocks. Compressing a block's contents by half still leaves the whole block allocated. To admit another request, the server needs a way to reuse the space inside that block or return a free block to the allocator.

## Choosing a command

The commands below use Codex syntax. If you already know which part of the project needs attention, invoke the corresponding skill directly.

| Command | When to use it |
| --- | --- |
| `$ccf-project-scaffolder` | Set up the project directory and LaTeX template for a venue. |
| `$ccf-pipeline-orchestrator` | Plan a study across several stages and track which steps depend on earlier results. |
| `$ccf-literature-searcher` | Find the closest prior work and check how each method works. |
| `$ccf-literature-monitor` | Check what has appeared since the previous literature search. |
| `$ccf-idea-optimizer` | Turn a rough observation into a research question and a proposed mechanism. |
| `$ccf-idea-reviewer` | Assess the value, novelty, and logic of a proposal before running experiments. |
| `$ccf-experiment-designer` | Choose workloads, baselines, metrics, and ablations for a claim. |
| `$ccf-research-engineer` | Reproduce a baseline, implement a change, or diagnose a failed run. |
| `$ccf-visual-composer` | Draw a system diagram or plot measurements from a results file. |
| `$ccf-paper-to-exemplar` | Extract reusable writing examples from a paper or passage. |
| `$ccf-paper-writer` | Draft or revise a section using the method description and results. |
| `$ccf-paper-reviewer` | Check whether the paper's evidence supports its conclusions. |
| `$ccf-integrity-auditor` | Trace numbers and citations in a draft back to their sources. |
| `$ccf-submission-checker` | Check the PDF, page limit, and anonymity rules for a specific venue and year. |
| `$ccf-rebuttal-writer` | Draft responses to reviewers and track the revisions each response requires. |

## Example prompts

For the KV cache example, start by checking how earlier systems make compressed space available to other requests.

```text
$ccf-literature-searcher Find papers on KV cache compression in
paged serving systems. For each paper, identify the allocation
unit and explain when another request can use the saved space.
Cite the relevant section and flag any missing details.
```

Suppose the proposal is to pack two compressed blocks into one physical block. Give the reviewer the proposal and the papers from the search.

```text
$ccf-idea-reviewer Compare the proposed packing scheme with the
closest methods above. What changes in the allocator? Which parts
of the proposal have already appeared in prior work?
```

To isolate the effect of packing, keep the compression method fixed.

```text
$ccf-experiment-designer Compare compression alone with compression
plus packing. Use the same model, request trace, and KV memory
budget. Specify how to measure compressed bytes, free blocks,
and the number of requests that can run concurrently.

$ccf-research-engineer Trace the allocation and release paths in
this repository. Where should we count a block as free? Show how
to check that a second request can actually allocate it.
```

## Choosing a reviewer

The same draft can go to different reviewers. Use `$ccf-idea-reviewer` if the question is whether the packing scheme contributes a new idea. Once the draft claims that packing increases serving capacity, ask `$ccf-paper-reviewer` to check the evidence.

```text
$ccf-paper-reviewer Read the evaluation section. Which results
show that the server admitted more requests under the same memory
budget? Flag any claim that relies on compression ratio alone.
```
