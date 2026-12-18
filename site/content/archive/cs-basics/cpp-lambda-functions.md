---
url: /blog/cs-basics/cpp-lambda-functions/
title: 'C++ 4: Predicates, Lambdas, and Function Objects'
content_lang: en
date: '2026-05-01T21:49:31.283Z'
author: Nan Lin
draft: false
tags:
- C++
categories:
- programming-language
- cs-basics
show_toc: true
aliases:
- /posts/c-basics-lambda-functions/
- /en/posts/c-basics-lambda-functions/
abbrlink: c-basics-lambda-functions
description: A predicate answers a yes-or-no question.
---

A predicate answers a yes-or-no question. Passing it to an algorithm separates traversal from the choice of which elements match.

## A reusable search

```cpp
template<class It, class Pred>
It find_pred(It first, It last, Pred matches) {
    while (first != last && !matches(*first)) ++first;
    return first;
}
```

A named function such as `isVowel` works for a fixed rule. To compare numbers with a threshold computed at runtime, the predicate needs access to that value too.

## Capture a threshold

![A lambda's capture list appears before its parameters.](/media/posts/cs-basics/Attachments/lambda_syntax.png)

```cpp
#include <algorithm>
#include <numeric>
#include <vector>
int main() {
    std::vector<int> v{1, 3, 5, 7, 9};
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    auto below = [mean](int x) { return x < mean; };
    auto count = std::count_if(v.begin(), v.end(), below);
    return count == 2 ? 0 : 1;
}
```

The initial `0.0` selects a floating-point accumulator. For a general input, check for an empty range before dividing.

![Value captures store a copy and reference captures refer to existing objects.](/media/posts/cs-basics/Attachments/lambda_captures.png)

Use `[]` for no captures, `[mean]` for a snapshot, or `[&mean]` to observe later changes. A reference capture must remain valid whenever the lambda runs. Returning a lambda that holds references to local variables can leave dangling references.

## A named functor

A lambda expression creates an object of a unique closure type. A class with a call operator can express the same state explicitly.

```cpp
struct Below {
    double threshold;
    bool operator()(int x) const { return x < threshold; }
};
Below below_five{5.0};
```

![Captured values correspond to state held by a callable object.](/media/posts/cs-basics/Attachments/functors_and_lambda.png)

For a multiplication functor, return the product's numeric type. A `bool` return type converts every nonzero product to `true`.
