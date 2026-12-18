---
url: /blog/dsa/linked-list/
title: Linked Lists and Stable Iterators
content_lang: en
date: '2026-04-25T08:52:42.011Z'
author: Nan Lin
draft: false
tags:
- Data Structures
categories:
- data-structures-and-algorithms
- cs-basics
show_toc: true
aliases:
- /posts/linked-list/
- /en/posts/linked-list/
abbrlink: linked-list
description: A linked list stores each element in a node.
---

A linked list stores each element in a node. A singly linked node points to its successor. A doubly linked node also points back to its predecessor.

![Inserting a node changes the links between its neighbors.](/media/posts/DSA/Attachments/LinkedList.png)

## When insertion is constant time

Given an iterator to a position in `std::list`, inserting one element before it takes constant time. Finding the position by index still takes linear time. A vector often wins for sequential scans because its elements sit next to each other in memory.

```cpp
#include <list>
std::list<int> xs{1, 3};
auto pos = xs.begin();
++pos;
auto two = xs.insert(pos, 2);
pos = xs.erase(two);  // points to 3
xs.splice(xs.begin(), xs, pos); // {3, 1}
```

Only iterators to erased nodes become invalid on erasure. Splicing a node within a list preserves its iterator, which makes the operation useful for an [LRU cache](/blog/dsa/lru/). For a singly linked `std::forward_list`, keep the predecessor and use `insert_after` or `erase_after`.

See the [std::list interface diagram](https://hackingcpp.com/cpp/std/list_crop.png).

## Related reading

- [Two-pointer techniques for linked lists](https://labuladong.online/zh/algo/essential-technique/linked-list-skills-summary/) (in Chinese)
