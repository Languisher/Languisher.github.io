---
url: /blog/cs-basics/cpp-string/
title: 'C++ 5: Building and Parsing Strings'
content_lang: en
date: '2026-05-03T09:13:37.731Z'
author: Nan Lin
draft: false
tags:
- C++
categories:
- programming-language
- cs-basics
show_toc: true
aliases:
- /posts/cpp-string/
- /en/posts/cpp-string/
abbrlink: cpp-string
description: Use an output string stream when a result combines text with formatted values.
---

Use an output string stream when a result combines text with formatted values. Use an input string stream when a string already exists and you want to extract fields.

## Building the output

```cpp
std::ostringstream os;

os << "this";
os << " ";
os << "is";

std::string data = os.str();
```

Calling `str()` retrieves the accumulated string. For many small writes, retrieve it once at the end. A bidirectional `std::stringstream` is available if you need both input and output.

## Parsing the input

```cpp
std::string data = "this is";

std::istringstream is(data);

std::string word;
while (is >> word) {
    std::cout << word << std::endl;
}
```

For comma-separated tree nodes, whitespace extraction is insufficient. Supply a delimiter to `std::getline` and keep internal empty fields.

```cpp
#include <sstream>
#include <string>
#include <vector>
std::vector<std::string> split(const std::string& data, char sep = ',') {
    std::istringstream input(data);
    std::vector<std::string> result;
    std::string field;
    while (std::getline(input, field, sep))
        result.push_back(field);
    return result;
}
```

For `1,2,#,4,#,#,3,#,#,` the loop produces nine fields. A final separator alone produces no additional field. With `a,,` the second field is genuinely empty, so removing the last empty string unconditionally would lose information. If the file format treats a final delimiter as introducing one more field, explicitly append it when the input ends in the delimiter.

## Related reading

- [C++ 3: Streams, Extraction, and Flushing](/blog/cs-basics/cpp-3/)
