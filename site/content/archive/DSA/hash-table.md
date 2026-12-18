---
url: /blog/dsa/hash-table/
title: Hash Tables for Keys and Values
content_lang: en
date: '2026-04-23T21:36:16.110Z'
author: Nan Lin
draft: false
tags:
- Data Structures
categories:
- data-structures-and-algorithms
- cs-basics
show_toc: true
aliases:
- /posts/hash-table/
- /en/posts/hash-table/
lastmod: '2026-04-24T20:03:14.000Z'
abbrlink: hash-table
description: A dictionary maps each key to a value.
---

A dictionary maps each key to a value. A set only records membership. A hash table implements either interface by turning a key into a hash and mapping the hash to a bucket.

## From a scan to a lookup

To find two entries that sum to a target, scan the array once. For each value $x$, look up $t-x$ among the earlier values before inserting $x$. This avoids using one index twice. With expected constant-time lookups, the algorithm takes expected $O(n)$ time and $O(n)$ extra space.

![A table of previously seen keys replaces a repeated scan.](/media/posts/DSA/Attachments/HashAlgoOptimization.png)

## Collisions and key equality

Different keys can reach the same bucket. Separate chaining stores a collection of entries in each bucket. Open addressing probes other slots and must preserve probe paths when an entry is deleted. A tombstone is one way to do that.

Equal keys must have equal hashes. The reverse implication fails, so a lookup still compares keys. Keep the key's hash and equality behavior stable while it is stored. The load factor is the number of entries divided by the number of buckets. Rehashing redistributes entries and can invalidate iterators. In the worst case a lookup can take linear time.

## The C++ interface

In C++20, `contains` tests membership without insertion. For an absent key, `m[key]` inserts a value-initialized mapped value. Use `find` when you need both a presence test and access to the value.

```cpp
#include <iostream>
#include <string>
#include <unordered_map>
#include <unordered_set>

using namespace std;

int main() {
    unordered_map<int, string> m;  // key -> value
    unordered_set<int> s;

    m.insert({1, "one"});
    m[2] = "two";
    s.insert(10);
    s.insert(20);

    cout << "m[1] = " << m[1] << endl;

    if (m.contains(2)) {
        cout << "m contains key 2" << endl;
    }

    if (s.contains(10)) {
        cout << "set contains 10" << endl;
    }

    m.erase(1);
    s.erase(20);

    if (m.empty()) {
        cout << "map is empty" << endl;
    } else {
        cout << "map is not empty" << endl;
    }

    if (s.empty()) {
        cout << "set is empty" << endl;
    } else {
        cout << "set is not empty" << endl;
    }

    return 0;
}
```

## Related reading

- [Hash table fundamentals](https://labuladong.online/zh/algo/data-structure-basic/hashmap-basic/) (in Chinese)
