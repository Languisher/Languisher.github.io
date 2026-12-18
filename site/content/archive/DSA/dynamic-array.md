---
url: /blog/dsa/dynamic-array/
title: Dynamic Arrays with std::vector
content_lang: en
date: '2026-04-28T09:33:23.073Z'
author: Nan Lin
draft: false
tags:
- Data Structures
categories:
- data-structures-and-algorithms
- cs-basics
show_toc: true
aliases:
- /posts/dynamic-array/
- /en/posts/dynamic-array/
abbrlink: dynamic-array
description: A dynamic array stores elements contiguously and reserves space for growth.
---

A dynamic array stores elements contiguously and reserves space for growth. In C++, `size()` counts live elements and `capacity()` counts how many fit before reallocation. Calling `reserve(100)` on an empty vector still leaves it empty.

![Common vector operations.](/media/posts/DSA/Attachments/CPPDynamicArray.png)

[Diagram of vector size, capacity, and storage](https://hackingcpp.com/cpp/std/vector_memory_layout2.svg)

## Access and mutation

Use `v[i]` for a known valid index and `v.at(i)` for bounds checking. Call `front()`, `back()`, and `pop_back()` only on a nonempty vector.

```cpp
#include <vector>
std::vector<int> v{2, 5};
v.reserve(8);
v.push_back(8);
v.emplace_back(13);
v.insert(v.begin() + 1, {3, 4});
v.erase(v.begin() + 1, v.begin() + 3);
v.pop_back(); // {2, 5, 8}
v.clear();    // size is zero, capacity is unchanged
```

Appending costs amortized $O(1)$. Growth can move every element and invalidate all pointers, references, and iterators into the vector. Even without growth, insertion and erasure in the middle shift a suffix. Reacquire iterators at or after the change.

See the [sequence container guide](https://hackingcpp.com/cpp/std/sequence_containers#vector) for the full interface.
