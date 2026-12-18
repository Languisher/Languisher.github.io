---
url: /blog/cs-basics/cpp-apis/
title: A Quick Reference to C++ Container APIs
content_lang: en
date: '2026-04-24T19:39:32.170Z'
author: Nan Lin
draft: false
tags:
- C++
categories:
- programming-language
- cs-basics
show_toc: true
aliases:
- /posts/cpp-apis/
- /en/posts/cpp-apis/
abbrlink: cpp-apis
description: I use the hacking C++ reference sheets to check signatures and iterator behavior.
---

I use the [hacking C++ reference sheets](https://hackingcpp.com/cpp/cheat_sheets#hfold2a) to check signatures and iterator behavior. These are the operations I look up most often.

## Strings

Use `s.find(part)` to locate a substring. Check against `std::string::npos` before doing arithmetic on the result. The second argument to `s.substr(pos, count)` is a length. See the [string interface](https://hackingcpp.com/cpp/std/string_crop.png).

## Sequence containers

The [sequence container chart](https://hackingcpp.com/cpp/std/sequence_containers_crop.png) compares storage and mutation costs. In the [vector interface](https://hackingcpp.com/cpp/std/vector_crop.png), distinguish `reserve`, which changes capacity if necessary, from `resize`, which changes the number of elements. Both `erase(first,last)` and algorithm ranges exclude `last`.

## Associative containers

The [associative container chart](https://hackingcpp.com/cpp/std/associative_containers_crop.png) separates ordered and hashed lookup. A [hash map](https://hackingcpp.com/cpp/std/unordered_map_crop.png) offers `find` to return an iterator, `at` for checked access, and `try_emplace` to construct a value only on insertion. C++20 adds `contains` for a presence test.
