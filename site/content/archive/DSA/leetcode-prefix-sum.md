---
url: /blog/dsa/leetcode-prefix-sum/
title: Prefix Sums for Array and Matrix Queries
content_lang: en
date: '2026-04-23T20:10:31.024Z'
author: Nan Lin
draft: false
tags:
- Algorithms
categories:
- data-structures-and-algorithms
- cs-basics
show_toc: true
aliases:
- /posts/leetcode-prefix-sum/
- /en/posts/leetcode-prefix-sum/
abbrlink: leetcode-prefix-sum
description: A prefix sum turns a range query on a fixed array into two lookups.
---

A prefix sum turns a range query on a fixed array into two lookups. Store $P[0]=0$ and $P[i+1]=P[i]+a[i]$. Then $P[i]$ contains the sum of the first $i$ elements.

## One dimension

For inclusive endpoints $l,r$, subtract the prefix ending just before $l$ from the prefix through $r$. The result is $P[r+1]-P[l]$. For $[2,3,5,7]$, the prefixes are $[0,2,5,10,17]$, so the sum over indices 1 through 2 is $10-2=8$.

![The leading zero makes a query starting at index zero an ordinary subtraction.](/media/posts/DSA/Attachments/prefix_sum_array_summary-1.png)

The following [range sum](https://leetcode.cn/problems/range-sum-query-immutable/description/) examples use `std::vector` and assume valid indices.

```cpp
class NumArray {
private:
    vector<int> data;
    vector<long long> prefix_sum;
public:
    NumArray(vector<int>& nums)
        : data(nums)
        , prefix_sum(nums.size() + 1){
        // prefix_sum[0] = 0 by value initialization
        for (int i = 1; i <= nums.size(); i++) {
            prefix_sum[i] = prefix_sum[i-1] + data[i-1];
        }
    }

    long long sumRange(int left, int right) {
        return prefix_sum[right + 1] - prefix_sum[left];
    }
};
```

## Two dimensions

Let $P[i,j]$ sum the first $i$ rows and first $j$ columns. Add a zero row and column. The upper and left prefixes count their shared rectangle twice, so subtract it once.

$$
P[i+1,j+1]=a[i,j]+P[i,j+1]+P[i+1,j]-P[i,j].
$$

![The overlap appears in both smaller rectangles.](/media/posts/DSA/Attachments/prefix_sum_matrix.png)

For rows $[a,b)$ and columns $[c,d)$ the answer is $P[b,d]-P[a,d]-P[b,c]+P[a,c]$. The code accepts inclusive upper endpoints and adds one.

```cpp
class NumMatrix {
private:
    vector<vector<long long>> prefix_sum;
public:
    NumMatrix(vector<vector<int>>& matrix)
        : prefix_sum(matrix.size()+1,
            vector<long long>((matrix.empty() ? 0 : matrix[0].size())+1, 0)){
        // prefix_sum[0, *] = 0;
        // prefix_sum[*, 0] = 0;
        for (int i=1; i<=matrix.size(); i++) {
            for (int j=1; j<=matrix[0].size(); j++) {
                prefix_sum[i][j] = prefix_sum[i-1][j]
                    + prefix_sum[i][j-1] - prefix_sum[i-1][j-1]
                    + matrix[i-1][j-1];
            }
        }
    }

    long long sumRegion(int row1, int col1, int row2, int col2) {
        return prefix_sum[row2+1][col2+1] - prefix_sum[row2+1][col1]
            - prefix_sum[row1][col2+1] + prefix_sum[row1][col1];

    }
};
```

![Four corners determine the rectangle sum.](/media/posts/DSA/Attachments/prefix_sum_matrix_summary.png)

## When to use it

Construction takes time and space linear in the input size. Each query costs $O(1)$. A point change can invalidate many stored prefixes. For frequent updates consider a Fenwick tree. Range maxima need a different structure because subtracting two prefix maxima cannot recover the maximum between them.
