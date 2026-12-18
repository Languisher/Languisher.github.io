---
url: /blog/dsa/priority-queue/
title: Binary Heaps and Priority Queues
content_lang: en
date: '2026-05-01T21:54:12.428Z'
author: Nan Lin
draft: false
tags:
- Data Structures
categories:
- data-structures-and-algorithms
- cs-basics
show_toc: true
aliases:
- /posts/priority-queue/
- /en/posts/priority-queue/
lastmod: '2026-05-16T07:59:21.000Z'
abbrlink: priority-queue
description: A priority queue provides access to the item with the highest priority.
---

A priority queue provides access to the item with the highest priority. With a binary heap, inspecting that item takes constant time. Inserting an item or removing the top takes logarithmic time in the heap, apart from occasional growth of the backing array.

## The heap invariant

A binary heap is a complete binary tree. Fill the last level from left to right. In a max-heap, each parent is **at least as large** as either child. Equal keys are legal. The root is a maximum, but the left and right subtrees have no ordering relative to one another.

![A max-heap and its array representation.](/media/posts/DSA/Attachments/MaxBinaryHeap.png)

For zero-based index $i$, the children occupy $2i+1$ and $2i+2$. The parent of a nonroot node is $\lfloor(i-1)/2\rfloor$. These indices let us store the tree in a contiguous array without child pointers.

## Restoring order

Append a new item, then swap it with its parent while its priority is higher. Only the path to the root can violate the invariant.

![Insertion moves the new key up the tree.](/media/posts/DSA/Attachments/MaxBinaryHeapInsert.png)

To remove the root, move the final item into its slot and shrink the heap. Swap downward with the higher-priority child until both children satisfy the invariant. A bottom-up heap construction takes $O(n)$ because most nodes are near the leaves.

![Removing the maximum and restoring heap order.](/media/posts/DSA/Attachments/MaxBinaryHeapDelete.png)

## Choosing a C++ comparator

The default `std::priority_queue<int>` exposes the largest element. The comparator must define a strict weak ordering. A true comparison places the first argument below the second in priority.

```cpp
#include <queue>
#include <functional>
#include <vector>
std::priority_queue<int, std::vector<int>, std::greater<int>> smallest;
struct ListNode { int val; };
auto cmp = [](const ListNode* a, const ListNode* b) {
    return a->val < b->val;
};
std::priority_queue<ListNode*, std::vector<ListNode*>, decltype(cmp)> largest(cmp);
```

Read `top()` before calling `pop()`. This example prints 40, 30, 20, and 10.

```cpp
#include <iostream>
#include <queue>
using namespace std;

int main(){

    // Create a max-heap priority queue (default)
    priority_queue<int> pq;

    pq.push(30);
    pq.push(10);
    pq.push(20);
    pq.push(40);

    cout << "Elements removed from priority queue in order:\n";

    while (!pq.empty()){
        cout << pq.top() << " ";
        pq.pop();
    }

    return 0;
}
```

## Related reading

- [Priority queues in C++](https://zhuanlan.zhihu.com/p/679669848) (in Chinese)
- [Priority Queue in C++ STL](https://www.geeksforgeeks.org/cpp/priority-queue-in-cpp-stl/) (GeeksforGeeks)
