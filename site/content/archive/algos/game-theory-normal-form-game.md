---
url: /blog/algos/game-theory-normal-form-game/
title: 'Game Theory 2: Normal Form and Dominance'
content_lang: en
date: '2026-05-10T19:29:03.117Z'
author: Nan Lin
draft: false
tags:
- Game Theory
categories:
- course-notes
show_toc: true
aliases:
- /posts/game-theory-normal-form-game/
- /en/posts/game-theory-normal-form-game/
abbrlink: game-theory-normal-form-game
description: In a pricing game, a firm's profit depends on both its own price and its competitors' prices.
---

In a pricing game, a firm's profit depends on both its own price and its competitors' prices. A normal-form game specifies the players, the strategies available to each, and a payoff for every combination.

## Reading a payoff matrix

```math
G = \bigl(N, (S_i)_{i\in N}, (g_i)_{i\in N}\bigr).
```

Player $i$ chooses $s_i\in S_i$. A profile $s=(s_i,s_{-i})$ specifies every player's strategy. The opponents' profile belongs to $S_{-i}=\prod_{j\ne i}S_j$. Player $i$ receives $g_i(s_i,s_{-i})$. A pure strategy in a sequential game can specify actions at several possible decision points.

In the prisoner's dilemma, $T$ means testify and $S$ means stay silent. The row player's payoff comes first. Higher numbers are better, including when both numbers are negative.

```math
\begin{array}{c|cc}
 & T & S \\
\hline
T & \textcolor{blue}{(-3,-3)}& \textcolor{red}{(0,-4)} \\
S & (-4,0) & (-1,-1)
\end{array}
```

Against $T$, testifying yields $-3$ instead of $-4$. Against $S$, it yields $0$ instead of $-1$. Both players face the same incentives. They each choose $T$, although both would prefer the outcome $(S,S)$.

## Strict and weak dominance

Strategy $a$ **strictly dominates** $b$ if $g_i(a,s_{-i})>g_i(b,s_{-i})$ for every opponents' profile. A strictly dominant strategy beats every alternative this way. When everyone has one, the resulting profile is the unique Nash equilibrium.

For **weak dominance**, require at least as high a payoff everywhere and a strictly higher payoff somewhere. The condition must hold against the same opponents' profile on both sides. A strategy that wins against one particular opponent choice may lose against another.

### A second-price auction

Consider one object, sealed bids, private values, and utility equal to value minus payment for the winner. Losing pays zero. Let $v$ be my value and $m$ the highest rival bid. The winner pays the second-highest bid.

- If $m<v$, winning gives positive surplus $v-m$. Bidding too little risks losing it.
- If $m>v$, winning loses money. Overbidding can create that loss.
- If $m=v$, I earn zero either way, including when a tie is broken against me.

Bidding $v$ is therefore weakly dominant under the usual independent bid choices and fixed tie-breaking rule. Many different bids yield the same payoff for a given $m$, so the argument cannot establish strict dominance.

## Iterated deletion

Compare rows using the first payoff in each cell. Compare columns using the second. Delete a strictly dominated strategy, then repeat against the surviving strategies. A strategy may become dominated only after a column or row disappears.

![At each step compare payoffs only against the remaining opponent choices.](/media/posts/algos/Attachments/Example-IDSDS.png)

Strict deletion preserves equilibria in finite games. If one strategy per player remains, the game is dominance-solvable. If several remain, use best responses to continue. Deleting weakly dominated strategies can remove equilibria and the order can matter.

## Related reading

- [Game Theory 1: Stable Matching and Deferred Acceptance](/blog/algos/game-theory-gale-shapley/)
- [Game Theory 3: Best Responses and Nash Equilibrium](/posts/game-theory-nash-equilibre/)
