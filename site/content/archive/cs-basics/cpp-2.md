---
url: /blog/cs-basics/cpp-2/
title: 'C++ 2: Standard Containers and Iterators'
content_lang: en
date: '2026-04-18T08:36:17.329Z'
author: Nan Lin
draft: false
tags:
- C++
categories:
- programming-language
- cs-basics
show_toc: true
aliases:
- /posts/cpp-2/
- /en/posts/cpp-2/
lastmod: '2026-04-24T20:00:04.000Z'
abbrlink: cpp-2
description: Choose a container by the operation you perform most often.
---

Choose a container by the operation you perform most often. Access by position, ordered lookup, and stable references lead to different choices.

## Sequence containers

A vector stores objects contiguously. Indexing is constant time, appending is amortized constant time, and erasing near the front shifts a suffix.

![Vector size and capacity.](/media/posts/cs-basics/Attachments/container_vector.png)

A deque supports constant-time insertion at either end and constant-time indexing. Its storage can be segmented. Use `front` and `back` for the ends, `at` for checked indexing, and `erase(first,last)` for a half-open range.

![A deque grows at both ends.](/media/posts/cs-basics/Attachments/container_deque.png)

A fixed-size `std::array<T,N>` keeps its extent in its type. A `std::list` trades random access for stable nodes and constant-time insertion at a known position. A `std::forward_list` only supports forward traversal.

## Associative containers

A map stores key-value pairs ordered by its comparator. A set stores just keys. The ordered versions support logarithmic lookup and ordered range queries. The multi variants allow equivalent keys.

![Ordered map operations.](/media/posts/cs-basics/Attachments/container_map.png)

Hash-based containers provide average constant-time lookup and no sorted iteration order. A rehash invalidates iterators. Accessing a missing key with `operator[]` inserts a mapped value. Use `find` if a miss should leave the container unchanged.

![An unordered map organizes keys into buckets.](/media/posts/cs-basics/Attachments/container_unordered_map.png)

![Compare the cost of lookup, insertion, and traversal.](/media/posts/cs-basics/Attachments/container_summary.png)

## Iterators and ranges

A range starts at `begin()` and excludes `end()`. The past-the-end iterator is a sentinel position and cannot be dereferenced. This loop visits each pair in key order without copying the strings.

```cpp
#include <iostream>
#include <map>
#include <string>
int main() {
    std::map<std::string, int> counts{{"Alice", 1}, {"Bob", 2}};
    for (auto it = counts.begin(); it != counts.end(); ++it)
        std::cout << it->first << ' ' << it->second << '\n';
    for (auto& [name, count] : counts) ++count;
}
```

![Dereference an iterator to access its element and increment it to advance.](/media/posts/cs-basics/Attachments/c%2B%2B%20iterator%20example.png)

Input iterators support reading and may be single-pass. Output iterators support writing. Forward iterators allow repeated passes. Bidirectional iterators add decrement. Random-access iterators permit constant-time jumps. A contiguous iterator also guarantees contiguous storage for the elements.

![Iterator capabilities determine which algorithms apply.](/media/posts/cs-basics/Attachments/iterator_types.png)

An ordinary pointer into an array is a contiguous iterator. For `int x = 106` and `int* p = &x`, `*p` refers to `x`. Avoid using an iterator or pointer after its element has been erased or the underlying allocation replaced.

## Related reading

- [A Quick Reference to C++ Container APIs](/blog/cs-basics/cpp-apis/)
