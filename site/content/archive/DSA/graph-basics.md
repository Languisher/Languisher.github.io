---
url: /blog/dsa/graph-basics/
title: Graphs, Degrees, and Adjacency Lists
content_lang: en
date: '2026-05-16T08:14:08.395Z'
author: Nan Lin
draft: false
tags:
- Data Structures
- Graph Theory
categories:
- graph-theory
- cs-basics
show_toc: true
aliases:
- /posts/graph-basics/
- /en/posts/graph-basics/
abbrlink: graph-basics
---

A graph $G=(V,E)$ models relationships between objects. In a social network, each account is a vertex. A follow is a directed edge $(u,v)$, whereas a mutual friendship can be represented by the unordered pair $\{u,v\}$.

## Edges and degree

A simple undirected graph has neither self-loops nor duplicate edges. With $n$ vertices it can contain at most $n(n-1)/2$ edges. A simple directed graph without loops allows both directions, for a maximum of $n(n-1)$. A weight $w(u,v)$ can represent distance, cost, or time. A zero-cost edge still exists, so reserve a distinct marker for absent edges.

In an undirected graph the degree counts incident edge ends. A loop contributes two. Summing degrees counts every edge twice. In a directed graph the sum of in-degrees and the sum of out-degrees each equal $|E|$.

## Connectivity and traversal

An undirected connected component is a maximal set of vertices joined by paths. A connected graph has one component. For directed graphs, strong connectivity requires reachability in both directions. Weak connectivity ignores orientation.

A tree is a connected, acyclic undirected graph. It has $n-1$ edges and exactly one simple path between each pair. A forest with $c$ components has $n-c$ edges. Breadth-first search visits vertices by hop count. Depth-first search follows a branch until it must backtrack. Mark visited vertices to avoid cycles and restart from unvisited vertices to cover disconnected components.

## Sparse and dense representations

An adjacency list stores each vertex's outgoing edges. The lists occupy $O(|V|+|E|)$ space and a full traversal takes the same order of time.

![Each row lists the neighbors of one vertex.](/media/posts/DSA/Attachments/GraphAdjacencyList.png)

An adjacency matrix spends $O(|V|^2)$ space for constant-time edge lookup. Scanning one row costs $O(|V|)$ even for an isolated vertex. Lists usually suit sparse graphs, while dense graphs can benefit from a compact matrix.

![Row and column indices select the endpoints of an edge.](/media/posts/DSA/Attachments/GraphAdjacencyMatrix.png)

## A weighted directed graph in C++

This implementation permits parallel edges. Removing the first matching edge or testing adjacency costs $O(1+\deg^+(u))$. To store an undirected edge between distinct vertices, insert both directions.

```cpp
#include <vector>
class Graph {
    struct Edge { int to, weight; };
    std::vector<std::vector<Edge>> out;
public:
    explicit Graph(std::size_t n) : out(n) {}

    void addEdge(int from, int to, int weight) {
        (void)out.at(to); // Check the destination as well as the source.
        out.at(from).push_back({to, weight});
    }
    bool isNeighbor(int from, int to) const {
        for (const auto& e : out.at(from))
            if (e.to == to) return true;
        return false;
    }
    void removeEdge(int from, int to) {
        auto& edges = out.at(from);
        for (auto it = edges.begin(); it != edges.end(); ++it) {
            if (it->to == to) {
                edges.erase(it);
                return;
            }
        }
    }
};
```

## Related reading

- [Adjacency lists in C](https://blog.csdn.net/jnu_simba/article/details/8866844) (in Chinese)
- [Representing a graph with lists](https://www.cnblogs.com/aimmiao/p/9737661.html) (in Chinese)
- [Representing a graph with a matrix](https://www.cnblogs.com/aimmiao/p/9737654.html) (in Chinese)
