---
url: /blog/algos/game-theory-gale-shapley/
title: 'Game Theory 1: Stable Matching and Deferred Acceptance'
content_lang: en
date: '2026-05-10T08:46:28.640Z'
author: Nan Lin
draft: false
tags:
- Game Theory
categories:
- course-notes
show_toc: true
aliases:
- /posts/game-theory-gale-shapley/
- /en/posts/game-theory-gale-shapley/
abbrlink: game-theory-gale-shapley
description: Suppose each student ranks the universities and each university ranks the students.
---

Suppose each student ranks the universities and each university ranks the students. If every university admits its favorite applicant immediately, a student rejected elsewhere may later apply to a university that would have preferred that student to its first choice. Gale and Shapley's deferred acceptance algorithm lets the university revise a tentative offer.

## Preferences and blocking pairs

Start with two equally sized sets $A$ and $B$, one seat per university, and strict, complete rankings. For distinct candidates exactly one ranks above the other. The strict relation is irreflexive and transitive. Write $b_1\succ_a b_2$ when student $a$ prefers $b_1$.

![Each side ranks the members of the other side.](/media/posts/algos/Attachments/Gale-Shapley.png)

A matching is a bijection $\mu:A\to B$. A student and a university form a **blocking pair** if both would prefer one another to their assigned partners,

$$
b\succ_a\mu(a),\qquad a\succ_b\mu^{-1}(b).
$$

A matching is stable if it has no blocking pair. One person's desire to switch is insufficient.

## Student-proposing deferred acceptance

1. Each free student applies to the highest-ranked university that has not rejected them.
2. Each university holds its favorite among its current offer and new applicants. It rejects the others.
3. Rejected students try again. When nobody has another proposal to make, finalize the held offers.

Suppose Ana and Ben both prefer X to Y. X prefers Ben. X holds Ben and rejects Ana, who applies to Y. Ana prefers X to her assignment, but X prefers Ben, so Ana and X cannot block.

## Why this terminates and stays stable

Each of $n$ students proposes at most $n$ times. Under complete rankings, a student who exhausted every option would imply that all $n$ seats already hold other students, which is impossible. With rank tables and a pointer into each preference list, the procedure takes $O(n^2)$ time.

If $a$ prefers $b$ to the final assignment, $b$ must have rejected $a$. A university's held applicant can only improve, so $b$ prefers its final student to $a$. This rules out every potential blocking pair.

Among stable matchings, the result gives each proposer their best attainable partner. This does not imply a maximum sum of utilities. With quotas and preferences that rank applicants individually, a university can hold its best applicants up to its capacity. Ties and unacceptable matches require stating which form of stability is intended.

## Related reading

- [Game Theory 2: Normal Form and Dominance](/blog/algos/game-theory-normal-form-game/)
- [Game Theory 3: Best Responses and Nash Equilibrium](/posts/game-theory-nash-equilibre/)
