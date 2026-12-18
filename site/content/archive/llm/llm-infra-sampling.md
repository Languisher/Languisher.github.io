---
url: /blog/llm/llm-infra-sampling/
title: Sampling the Next Token
content_lang: en
date: '2026-04-11T20:57:23.862Z'
author: Nan Lin
draft: false
tags:
- LLM-Sampling
categories:
- llm-basics
show_toc: true
aliases:
- /posts/llm-infra-sampling/
- /en/posts/llm-infra-sampling/
abbrlink: llm-infra-sampling
description: At each generation step the language model returns a score for every vocabulary entry.
---

At each generation step the language model returns a score for every vocabulary entry. The decoding policy determines how those scores become a token.

![Common controls for text generation](/media/posts/llm/Attachments/LLMGenerationParameters.png)

## Logits and probabilities

![From a hidden vector to one logit per vocabulary entry](/media/posts/llm/Attachments/LLMLogits.png)

The output projection produces logits $z_t$. Greedy decoding chooses the largest logit. Random sampling draws from a categorical distribution, often after reshaping it or limiting its support.

## Temperature

```math
\forall t \in \mathcal{V}, \;
P_T(t) =
\frac{\exp\left(\frac{z_t}{T}\right)}{\sum_{t' \in \mathcal{V}} \exp\left(\frac{z_{t'}}{T}\right)}
```

For $0<T<1$, differences between logits grow and the most likely tokens receive more mass. A temperature above one flattens the distribution. Dividing by zero is undefined. Libraries commonly interpret zero as a request for greedy decoding.

![Lower temperatures concentrate probability on likely tokens](/media/posts/llm/Attachments/TemperatureImpact.png)

![Higher temperatures spread mass across alternatives](/media/posts/llm/Attachments/TemperatureImpact2.png)

## Which candidates survive?

Take sorted probabilities $[0.50,0.25,0.15,0.08,0.02]$.

| Rule | Selection | Surviving probabilities before renormalization |
|---|---|---|
| Top-k with $k=2$ | Two largest values | 0.50, 0.25 |
| Top-p with $p=0.85$ | Smallest leading set with at least 0.85 mass | 0.50, 0.25, 0.15 |
| Min-p with $p=0.2$ | Each value at least $0.2\times0.50$ | 0.50, 0.25, 0.15 |

A fixed count can include unlikely tokens when the distribution is sharp. A cumulative threshold can retain many tokens when it is flat. A relative threshold depends on the largest probability. Mask rejected logits and renormalize. Applying several filters in different orders can change the result.

## Discouraging repetition

![Repetition and other failure modes in generated text](/media/posts/llm/Attachments/LLMSamplingProblems.png)

For count $c_t$, a frequency penalty subtracts $\lambda c_t$ from the logit. A presence penalty subtracts $\lambda$ once if $c_t>0$. A common repetition penalty with factor $r>1$ divides a positive repeated logit by $r$ and multiplies a negative one by $r$. Check whether the implementation counts prompt tokens too. Strong penalties can suppress legitimate repetitions, including names and code identifiers.

## Beam search

The chain rule gives the probability of a sequence.

```math
P(x_{1}, \dots,x_{T}) = \prod_{t=1}^T p(x_{t}|x_{<t})
```

Greedy choices can miss the most probable continuation. Beam search expands a set of partial sequences, adds log probabilities to their scores and retains the best $k$ continuations across all parents. It approximates the search for a high-probability sequence.

In the width-two example, the first choices translate roughly as “eat” and “love.” The second step retains “love / eat” at 0.21 and “eat / you” at 0.18. After another expansion both winners descend from “love / eat,” with probabilities 0.084 and 0.063. A parent has no guaranteed place in the next beam.

![A width-two search can retain two children from the same parent](/media/posts/llm/Attachments/BeamSearchExample.png)

Branches can share prefix blocks until they diverge, then need distinct cache state. Summed log probabilities also tend to favor short completed sequences when comparing outputs of different lengths. Length normalization and stopping rules change that preference.

## Related reading

- [Sampling in language models](https://zhuanlan.zhihu.com/p/1981752176578667658) (in Chinese)
- [7 LLM Generation Parameters—What They Do and How to Tune Them?](https://www.marktechpost.com/2025/10/14/7-llm-generation-parameters-what-they-do-and-how-to-tune-them/)
