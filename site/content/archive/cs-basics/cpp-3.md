---
url: /blog/cs-basics/cpp-3/
title: 'C++ 3: Streams, Extraction, and Flushing'
content_lang: en
date: '2026-04-24T18:54:54.532Z'
author: Nan Lin
draft: false
tags:
- C++
categories:
- programming-language
- cs-basics
show_toc: true
aliases:
- /posts/cpp-3/
- /en/posts/cpp-3/
abbrlink: cpp-3
description: A stream separates formatting and parsing from the destination of the bytes.
---

A stream separates formatting and parsing from the destination of the bytes. The same insertion operator can write to a terminal, a file, or an in-memory string.

![Input and output streams connect program values to character sequences.](/media/posts/cs-basics/Attachments/stream_intro-1.png)

![File and string streams share the standard stream interfaces.](/media/posts/cs-basics/Attachments/stream_types.png)

## Extracting fields

Formatted extraction with `>>` skips leading whitespace by default. String extraction stops at the next whitespace. `std::getline` consumes its delimiter and leaves it out of the result.

![Insertion writes formatted data and extraction parses it.](/media/posts/cs-basics/Attachments/stream_io-1.png)

```cpp
#include <sstream>
#include <string>
std::istringstream input{"Bjarne Stroustrup C++ The language designer"};
std::string first, last, language, description;
if (input >> first >> last >> language)
    std::getline(input >> std::ws, description);
```

The last field contains `The language designer`. The manipulator `std::ws` consumes all leading whitespace, including newlines. Skip it when leading spaces carry meaning.

![Extraction advances through the string buffer.](/media/posts/cs-basics/Attachments/sstream_exetraction.png)

## Output and flushing

Writing `'\n'` adds a newline. `std::endl` adds one and flushes the stream. Frequent forced flushing can slow large output loops. To display a prompt without a newline, use `std::flush`. Flushing a C++ buffer does not guarantee durable storage on disk.

![A flush sends buffered output to the underlying stream buffer's destination.](/media/posts/cs-basics/Attachments/stream_flush-1.png)

```cpp
#include <fstream>
#include <stdexcept>
void append_result(int result) {
    std::ofstream out("results.txt", std::ios::app);
    if (!out) throw std::runtime_error("cannot open results.txt");
    out << result << '\n';
    out.close();
    if (!out) throw std::runtime_error("write failed");
}
```

An ordinary output file stream truncates an existing file on open. Append mode writes at the end. Close a stream before reusing it for another file.

## Mixing numbers and lines

![A newline left by formatted input can make the next line appear empty.](/media/posts/cs-basics/Attachments/cinvsgetline.png)

After reading a number with `std::cin >> n`, discard the rest of that line with `std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n')` if the next record starts on a new line. Include `<limits>`. For line-oriented input, use `while (std::getline(std::cin, line))` and parse each line with a fresh string stream. Test extraction itself so end-of-file never processes stale values.
