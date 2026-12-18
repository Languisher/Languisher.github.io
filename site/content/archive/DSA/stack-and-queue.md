---
url: /blog/dsa/stack-and-queue/
title: Stacks, Queues, and Deques in C++
content_lang: en
date: '2026-04-28T09:41:09.050Z'
author: Nan Lin
draft: false
tags:
- Data Structures
categories:
- data-structures-and-algorithms
- cs-basics
show_toc: true
aliases:
- /posts/stack-and-queue/
- /en/posts/stack-and-queue/
abbrlink: stack-and-queue
description: A stack removes the newest item first.
---

A stack removes the newest item first. A queue removes the oldest. A deque exposes both ends and also supports indexed access.

![A deque can grow at either end without shifting every element.](/media/posts/DSA/Attachments/CPPDeque.png)

## Choosing an interface

| Operation | `std::stack` | `std::queue` | `std::deque` |
| --- | --- | --- | --- |
| Add | `push`, `emplace` | `push`, `emplace` | `push_front`, `push_back`, or the corresponding `emplace` methods |
| Inspect | `top` | `front`, `back` | `front`, `back`, `at`, `operator[]` |
| Remove | `pop` | `pop` | `pop_front`, `pop_back` |
| Check size | `empty`, `size` | `empty`, `size` | `empty`, `size` |

The stack and queue adapters use a deque by default. A deque provides constant-time random access even though its storage can span multiple blocks. Insertion and erasure near the middle can move many elements.

## Read before removing

```cpp
#include <queue>
#include <stack>
std::queue<int> work;
std::stack<int> history;
for (int id : {4, 7}) {
    work.push(id);
    history.push(id);
}
int first = work.front(); // 4
work.pop();
int last = history.top(); // 7
history.pop();
```

The removal methods return no value. Check `empty()` first when the number of items is unknown. A reference to the removed item becomes invalid.
