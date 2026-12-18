---
url: /blog/dsa/lru/
title: An LRU Cache with a Hash Table and a Doubly Linked List
content_lang: en
date: '2026-05-17T18:51:46.442Z'
author: Nan Lin
draft: false
tags:
- Data Structures
categories:
- data-structures-and-algorithms
- cs-basics
show_toc: true
aliases:
- /posts/lru/
- /en/posts/lru/
abbrlink: lru
description: A least recently used cache evicts the entry whose last access lies furthest in the past.
---

A least recently used cache evicts the entry whose last access lies furthest in the past. Both a successful read and an update count as an access.

## Two views of the same entries

The hash table maps each key to a node. The doubly linked list orders those nodes by recency, with the oldest at the front. Each node stores its own key so eviction can remove the table entry directly.

![The table provides lookup and the list records access order.](/media/posts/DSA/Attachments/LRUImplementation.png)

On a hit, detach the node and append it at the most recent end. On a miss, leave the order unchanged. When inserting a new key into a full cache, remove the first real node. The two sentinel nodes never hold cache entries.

With capacity two, inserting 1 and 2 and then reading 1 leaves the order $[2,1]$. Inserting 3 evicts 2. These operations take expected $O(1)$ time, and storage grows linearly with capacity.

## A C++20 implementation

The list owns its nodes. Copying it would duplicate owning pointers, so the class disables copying. A zero-capacity cache discards writes. This example reserves the return value `-1` for misses. If every integer is a valid value, return an optional instead.

```cpp
#include <iostream>
#include <unordered_map> // use for HashMap

// Implementation: DoubleLinkedList
struct Node {
    int key, val; // val contains real data
    Node* prev;
    Node* next;

    Node(int k, int v)
        : key(k), val(v), prev(nullptr), next(nullptr) {}
};

class DoubleLinkedList {
private:
    Node* head; // dummy head, next = least recently used (LRU)
    Node* tail; // dummy tail, prev = most recently used (MRU)
    int size;

public:
    DoubleLinkedList() {
        // create dummy nodes
        head = new Node(0, 0);
        tail = new Node(0, 0);

        head->next = tail;
        tail->prev = head;

        size = 0;
    }

    DoubleLinkedList(const DoubleLinkedList&) = delete;
    DoubleLinkedList& operator=(const DoubleLinkedList&) = delete;

    ~DoubleLinkedList() {
        while (head) {
            Node* next = head->next;
            delete head;
            head = next;
        }
    }

    // add node to the tail (most recent position)
    void addLast(Node* x) {
        x->prev = tail->prev;
        x->next = tail;

        tail->prev->next = x;
        tail->prev = x;

        size++;
    }

    // remove a node from linked list
    void remove(Node* x) {
        x->prev->next = x->next;
        x->next->prev = x->prev;

        size--;
    }

    // remove and return the least recently used node
    Node* removeAndGetFirst() {
        // empty list
        if (head->next == tail)
            return nullptr;

        Node* first = head->next;

        remove(first);

        return first;
    }

    int getSize() {
        return this->size;
    }
};

// LRUCache
class LRUCache {
private:
    // key -> node address
    std::unordered_map<int, Node*> map;

    // maintain access order
    DoubleLinkedList cache;

    int capacity;

public:
    LRUCache(int c)
        : capacity(c) {}

private:
    // make a key the most recently used
    void make_recent(int key) {
        Node* x = map[key];

        // remove from original position
        cache.remove(x);

        // move to tail (MRU)
        cache.addLast(x);
    }

public:
    int get(int key) {
        if (!map.contains(key))
            return -1;

        // accessed => becomes recent
        make_recent(key);

        return map[key]->val;
    }

private:
    // add a new key-value pair as most recent
    void add_recent(int key, int val) {
        Node* x = new Node(key, val);

        cache.addLast(x);

        // map stores node pointer, not value
        map[key] = x;
    }

    // delete a key completely
    void delete_key(int key) {
        Node* x = map[key];

        cache.remove(x);

        map.erase(key);

        // avoid memory leak
        delete x;
    }

    // remove least recently used node
    void remove_least_recent() {
        Node* x = cache.removeAndGetFirst();

        if (x == nullptr)
            return;

        int delete_key = x->key;

        map.erase(delete_key);

        // free memory
        delete x;
    }

public:
    void put(int key, int val) {
        if (capacity <= 0) return;
        // key already exists => overwrite
        if (map.contains(key)) {
            delete_key(key);
            add_recent(key, val);
            return;
        }

        // cache full => remove LRU first
        if (capacity == cache.getSize()) {
            remove_least_recent();
        }

        // insert new node
        add_recent(key, val);
    }
};

int main() {
    LRUCache cache(2);

    cache.put(1, 1);
    cache.put(2, 2);

    std::cout << cache.get(1) << std::endl;

    cache.put(3, 3);

    std::cout << cache.get(2) << std::endl;

    cache.put(4, 4);

    std::cout << cache.get(1) << std::endl;
    std::cout << cache.get(3) << std::endl;
    std::cout << cache.get(4) << std::endl;

    return 0;
}
```

## Related reading

- [Hash Tables for Keys and Values](/blog/dsa/hash-table/)
