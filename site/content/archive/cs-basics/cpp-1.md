---
url: /blog/cs-basics/cpp-1/
title: 'C++ 1: Types, Structs, and Structured Bindings'
content_lang: en
date: '2026-04-18T08:34:22.563Z'
author: Nan Lin
draft: false
tags:
- C++
categories:
- programming-language
- cs-basics
show_toc: true
aliases:
- /posts/cpp-1/
- /en/posts/cpp-1/
abbrlink: cpp-1
description: When a function returns several related values, the type you choose determines how a caller reads them.
---

When a function returns several related values, the type you choose determines how a caller reads them. Use a struct when the fields have different meanings. A pair is convenient for two values with a familiar order. A tuple can hold more than two heterogeneous values.

## Packing and naming values

```cpp
#include <string>
#include <tuple>
#include <utility>
struct StanfordID {
    std::string name;
    std::string sunet;
    int idNumber;
};
StanfordID student{"Ada", "ada", 42};
using Roots = std::pair<double, double>;
Roots roots{2.0, 3.0};
std::tuple<int, std::string, double> record{2, "Ada", 80.8};
```

Read a pair through `first` and `second`. Read a tuple through `std::get<0>(record)` or unpack it. A `using` declaration introduces a name for an existing type. `auto` asks the compiler to deduce a type from the initializer.

## Initialization and structured bindings

Braces reject narrowing conversions such as `int x{3.5}`. They also affect constructor selection. A vector initialized with `(3, 7)` holds three sevens. With `{3, 7}` it holds two elements.

![Structured bindings give each component a local name.](/media/posts/cs-basics/Attachments/init_structured_binding-1.png)

```cpp
auto [id, name, grade] = record;
auto& [low, high] = roots;
low = -2; // roots.first is now -2
```

In C++17 the first binding creates a local copy of the tuple. The second refers to the original pair. For read-only access without copying, write `const auto& [a, b] = roots`.

## References and value categories

```cpp
int num = 5;
int& ref = num; // Reference
```

Assigning `ref = 10` changes `num`. It cannot reseat the reference. An lvalue identifies an object or function and can be const. An rvalue can be a temporary value or an expression identifying an object whose resources can be reused. A non-const lvalue reference generally needs a suitable lvalue. A const lvalue reference can also bind to a temporary. An rvalue reference such as `int&&` can bind to `42`.

![A reference and its referent give access to the same object.](/media/posts/cs-basics/Attachments/init_ref_example-1.png)

## Mutating a collection

A function parameter and its loop variable each have their own copy or reference semantics. Both references below matter.

```cpp
#include <vector>
void shift(std::vector<std::pair<int, int>>& nums) {
    for (auto& [a, b] : nums)
        std::swap(a, b);
}
```

With input `{{2,3},{4,5}}`, the first pair becomes `{3,2}`. Omitting the ampersand in the loop swaps the fields of a temporary copy. A reference to a const vector permits reading but cannot be used to call `push_back`.
