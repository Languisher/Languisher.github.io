---
url: /blog/algos/shortest-paths/
title: Shortest Paths with Dijkstra, DAG Relaxation, and Floyd–Warshall
content_lang: en
date: '2026-04-23T09:27:17.287Z'
author: Nan Lin
draft: false
tags:
- Graph Theory
categories:
- graph-theory
- cs-basics
show_toc: true
aliases:
- /posts/graphy-theory-shortest-path/
- /en/posts/graphy-theory-shortest-path/
lastmod: '2026-05-14T20:14:24.000Z'
abbrlink: graphy-theory-shortest-path
description: The right shortest-path algorithm depends on the edge weights and the structure of the graph.
---

The right shortest-path algorithm depends on the edge weights and the structure of the graph. For a single source $s$, set $d(s)=0$ and all other distances to infinity. Relaxing an edge $u\to v$ replaces $d(v)$ with $d(u)+w(u,v)$ when that value is smaller. Record $u$ as the predecessor of $v$ on each improvement.

## Dijkstra's algorithm

With nonnegative edge weights, select the unsettled vertex with the smallest tentative distance, settle it, and relax its outgoing edges. Any path through another unsettled vertex already costs at least that much when it first leaves the settled set. Nonnegative edges cannot lower the cost afterward.

![Single-source distances from A.](/media/posts/algos/Attachments/DijkstraExample.png)

The highlighted vertex is the pivot. D and F tie at distance 3, so either can go first.

```math
\begin{array}{c|c|cccccccc}
\text{step} & \text{pivot} & A & B & C & D & E & F & G & H \\
\hline
0 & - & 0 & \infty & \infty & \infty & \infty & \infty & \infty & \infty \\
1 & A & \textcolor{red}{0} & 8 & 1 & \infty & \infty & \infty & \infty & \infty \\
2 & C & 0 & 8 & \textcolor{red}{1} & 3 & 2 & \infty & \infty & \infty \\
3 & E & 0 & 8 & 1 & 3 & \textcolor{red}{2} & 3 & \infty & \infty \\
4 & D & 0 & 6 & 1 & \textcolor{red}{3} & 2 & 3 & 6 & \infty \\
5 & F & 0 & 6 & 1 & 3 & 2 & \textcolor{red}{3} & 6 & 4 \\
6 & H & 0 & 6 & 1 & 3 & 2 & 3 & 5 & \textcolor{red}{4} \\
7 & G & 0 & 6 & 1 & 3 & 2 & 3 & \textcolor{red}{5} & 4 \\
8 & B & 0 & \textcolor{red}{6} & 1 & 3 & 2 & 3 & 5 & 4 \\
\end{array}
```

The corresponding predecessor table lets us recover the path to G by tracing G, H, F, E, C, A backward.

```math
\begin{array}{c|c|cccccccc}
\text{step} & \text{pivot} & A & B & C & D & E & F & G & H \\
\hline
0 & - & - & - & - & - & - & - & - & - \\
1 & A & - & A & A & - & - & - & - & - \\
2 & C & - & A & A & C & C & - & - & - \\
3 & E & - & A & A & C & C & E & - & - \\
4 & D & - & D & A & C & C & E & D & - \\
5 & F & - & D & A & C & C & E & D & F \\
6 & H & - & D & A & C & C & E & H & F \\
7 & G & - & D & A & C & C & E & H & F \\
8 & B & - & D & A & C & C & E & H & F \\
\end{array}
```

A binary heap and adjacency lists give $O((|V|+|E|)\log |V|)$ time with decrease-key. If a heap implementation pushes updated entries instead, discard stale distances when popping. Negative edges invalidate the settling argument.

## A directed acyclic graph

![Acyclic edges allow negative costs without negative cycles.](/media/posts/algos/Attachments/DAG-MinPath-Example.png)

Process vertices in topological order. One valid order here is

```math
A,\ C,\ E,\ D,\ F,\ H,\ G,\ B
```

Every predecessor has already been processed when a vertex is reached. Relax each outgoing edge once, for $O(|V|+|E|)$ work including sorting. The tables show the distances and predecessors from A.

```math
\begin{array}{c|c|cccccccc}
\text{step} & \text{pivot} & A & C & E & D & F & H & G & B \\
\hline
0 & - & 0 & \infty & \infty & \infty & \infty & \infty & \infty & \infty \\
1 & A & \textcolor{red}{0} & 4 & \infty & 7 & \infty & \infty & \infty & 10 \\
2 & C & 0 & \textcolor{red}{4} & 2 & 7 & 9 & \infty & \infty & 10 \\
3 & E & 0 & 4 & \textcolor{red}{2} & 3 & 5 & \infty & \infty & 10 \\
4 & D & 0 & 4 & 2 & \textcolor{red}{3} & 5 & \infty & 5 & 7 \\
5 & F & 0 & 4 & 2 & 3 & \textcolor{red}{5} & 4 & 5 & 7 \\
6 & H & 0 & 4 & 2 & 3 & 5 & \textcolor{red}{4} & 1 & 7 \\
7 & G & 0 & 4 & 2 & 3 & 5 & 4 & \textcolor{red}{1} & 3 \\
8 & B & 0 & 4 & 2 & 3 & 5 & 4 & 1 & \textcolor{red}{3} \\
\end{array}
```

```math
\begin{array}{c|c|cccccccc}
\text{step} & \text{pivot} & A & C & E & D & F & H & G & B \\
\hline
0 & - & - & - & - & - & - & - & - & - \\
1 & A & - & A & - & A & - & - & - & A \\
2 & C & - & A & C & A & C & - & - & A \\
3 & E & - & A & C & E & E & - & - & A \\
4 & D & - & A & C & E & E & - & D & D \\
5 & F & - & A & C & E & E & F & D & D \\
6 & H & - & A & C & E & E & F & H & D \\
7 & G & - & A & C & E & E & F & H & G \\
8 & B & - & A & C & E & E & F & H & G \\
\end{array}
```

Changing the source to E leaves A and C unreachable. An implementation must skip relaxation from infinity, especially if it encodes infinity with a large integer.

```math
\begin{array}{c|c|cccccccc}
\text{step} & \text{pivot} & A & C & E & D & F & H & G & B \\
\hline
0 & - & \infty & \infty & 0 & \infty & \infty & \infty & \infty & \infty \\
1 & A & \infty & \infty & 0 & \infty & \infty & \infty & \infty & \infty \\
2 & C & \infty & \infty & 0 & \infty & \infty & \infty & \infty & \infty \\
3 & E & \infty & \infty & \textcolor{red}{0} & 1 & 3 & \infty & \infty & \infty \\
4 & D & \infty & \infty & 0 & \textcolor{red}{1} & 3 & \infty & 3 & 5 \\
5 & F & \infty & \infty & 0 & 1 & \textcolor{red}{3} & 2 & 3 & 5 \\
6 & H & \infty & \infty & 0 & 1 & 3 & \textcolor{red}{2} & -1 & 5 \\
7 & G & \infty & \infty & 0 & 1 & 3 & 2 & \textcolor{red}{-1} & 1 \\
8 & B & \infty & \infty & 0 & 1 & 3 & 2 & -1 & \textcolor{red}{1} \\
\end{array}
```

```math
\begin{array}{c|c|cccccccc}
\text{step} & \text{pivot} & A & C & E & D & F & H & G & B \\
\hline
0 & - & - & - & - & - & - & - & - & - \\
1 & A & - & - & - & - & - & - & - & - \\
2 & C & - & - & - & - & - & - & - & - \\
3 & E & - & - & - & E & E & - & - & - \\
4 & D & - & - & - & E & E & - & D & D \\
5 & F & - & - & - & E & E & F & D & D \\
6 & H & - & - & - & E & E & F & H & D \\
7 & G & - & - & - & E & E & F & H & G \\
8 & B & - & - & - & E & E & F & H & G \\
\end{array}
```

## Floyd–Warshall for all pairs

![A directed graph with four possible intermediate vertices.](/media/posts/algos/Attachments/Roy-Warshall-Floyd-MinPath-Example.png)

Initialize the diagonal to zero and absent edges to infinity. Keep the cheapest of any parallel edges and the empty path on the diagonal. After step $k$, paths may use the first $k$ vertices as intermediates.

$$
D^{(k)}_{ij}=\min\{D^{(k-1)}_{ij},D^{(k-1)}_{ik}+D^{(k-1)}_{kj}\}.
$$

```math
D^{(0)}
=
\begin{array}{c|rrrr}
 & A & B & C & D \\
\hline
A & 0 & 3 & \infty & 8 \\
B & \infty & 0 & 2 & \infty \\
C & \infty & \infty & 0 & 4 \\
D & \infty & 1 & \infty & 0 \\
\end{array}
```

Allowing A changes nothing. Allowing B gives $A\to C$ cost 5 and $D\to C$ cost 3.

```math
D^{(2)}
=
\begin{array}{c|rrrr}
 & A & B & C & D \\
\hline
A & 0 & 3& \textcolor{red}{5} & 8 \\
B & \infty & 0 & 2 & \infty \\
C & \infty & \infty & 0 & 4 \\
D & \infty & 1 & \textcolor{red}{3} & 0 \\
\end{array}
```

Through C we obtain $B\to D$ cost 6. The candidate $A\to C\to D$ costs 9, so the direct edge of cost 8 stays. Through D we obtain $C\to B$ cost 5.

```math
D^{(4)}
=
\begin{array}{c|rrrr}
 & A & B & C & D \\
\hline
A & 0 & \textcolor{red}{3} & \textcolor{red}{5} & 8 \\
B & \infty & 0 & \textcolor{red}{2} & 6 \\
C & \infty & \textcolor{red}{5} & 0 & 4\\
D & \infty & 1 & 3 & 0 \\
\end{array}
```

For path reconstruction keep the predecessor of the destination. When a path through $k$ improves the distance, assign $P_{ij}=P_{kj}$.

```math
P
=
\begin{array}{c|rrrr}
 & A & B & C & D \\
\hline
A & - & A & B & A \\
B & - & - & B & C \\
C & - & D & - & C \\
D & - & D & B & - \\
\end{array}
```

The outer loop must iterate over the intermediate vertex. The in-place algorithm uses $O(n^3)$ time and $O(n^2)$ space. A negative diagonal entry identifies a negative cycle. Pairs that can reach that cycle and continue to the destination have no finite minimum.
