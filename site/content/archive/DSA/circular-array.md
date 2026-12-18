---
url: /blog/dsa/circular-array/
title: Circular Arrays and Ring Buffers
content_lang: en
date: '2026-04-23T21:05:22.192Z'
author: Nan Lin
draft: false
tags:
- Data Structures
categories:
- data-structures-and-algorithms
- cs-basics
show_toc: true
aliases:
- /posts/circular-array/
- /en/posts/circular-array/
abbrlink: circular-array
description: A ring buffer supports constant-time updates at both ends of a fixed-size array.
---

A ring buffer supports constant-time updates at both ends of a fixed-size array. Removing the first element advances an index, so the remaining elements stay in place.

![The front and rear indices wrap around the same allocation.](/media/posts/DSA/Attachments/CircularArray.png)

## A half-open interval

For capacity $C>0$, store the front index $f$ and the element count $n$. The next insertion slot at the back is $r=(f+n)\bmod C$. Logical element $i$ occupies $(f+i)\bmod C$ for $0\le i<n$.

| Operation | Steps |
| --- | --- |
| Push front | Decrement $f$ modulo $C$, write there, then increment $n$. |
| Push back | Write at $r$, then increment $n$. |
| Pop front | Read at $f$, advance $f$ modulo $C$, then decrement $n$. |
| Pop back | Read at $(r+C-1)\bmod C$, then decrement $n$. |

Check for an empty buffer before either pop. When $f=r$, the buffer can be empty **or full**. The count distinguishes them. Another design leaves one slot unused.

## Wrapping an index

With $C=5$, $f=4$, and $n=3$, the elements occupy slots 4, 0, and 1. The next back insertion goes to slot 2. In C++, use `f == 0 ? C - 1 : f - 1` to step backward safely. On a full buffer, reject a push, overwrite the oldest entry, or allocate a larger array. That last choice requires copying the elements in logical order.
