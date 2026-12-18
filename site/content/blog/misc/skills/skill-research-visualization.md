---
content_lang: en
title: "Skill: Research Visualization"
subtitle: ""
date: 2026-12-09
author: ""
draft: false
description: "Build a literature map from a seed paper, keep evidence for each relationship, and export a linked SVG timeline."
tldr: ""
categories: []
tags:
  - skill
show_toc: true
---

Which earlier methods did the authors use, and which did they cite only as background? I built [Research Visualization](https://github.com/Languisher/research-visualization) to help me answer that question across a reading list.

The skill starts with a paper or a reading list. It follows references to earlier work and looks for later papers that cite the starting papers. It saves the reading queue and evidence locally so I can resume the review.

## Reading the map

A citation tells me where to look. To label a relationship, I check the methods section and, when needed, the implementation details and experiments. For example, a paper can compare against an earlier method without adopting it. I record the paper version, the relevant section, and the reason for the label.

The timeline shows when the selected papers appeared. A separate relation matrix records how pairs of papers are connected. The coverage notes distinguish papers I have checked from those still waiting for review or blocked by unavailable full text.

![A sample timeline for MoE expert offloading. Read across a row to follow one topic over time.](Attachments/Pasted%20image%2020261209161546.png)

## Starting a review

For a separate review of expert compression, first [install the skill and its rendering dependencies](https://github.com/Languisher/research-visualization/tree/main/skills/research-visualization). Then try this prompt in Codex.

```text
$research-visualization Start with DPMA: Learning to Compress
Mixture-of-Experts Models. Follow citations in both directions.
For each candidate, check how the method treats experts. Record the
paper version and the section supporting each classification.
Keep unverified papers in the queue. Export a linked timeline and
a reading map with the evidence behind each connection.
```

## Checking the output

Open the exported SVG in a browser to follow a paper link. The PNG above is a static preview. For a worked example, download the [example files](https://github.com/Languisher/research-visualization/tree/main/docs/examples) together. The relation matrix links to a local explorer that displays the evidence for each pair.

The structured input also lets me regenerate a figure after correcting a label or adding a paper. A gap on the timeline means the current dataset has no entry there. It says nothing about papers still in the queue.
