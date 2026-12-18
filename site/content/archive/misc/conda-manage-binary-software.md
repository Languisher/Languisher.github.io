---
url: /blog/misc/conda-manage-binary-software/
title: Installing Command-Line Tools Without sudo
content_lang: en
date: '2026-04-26T12:10:46.250Z'
author: Nan Lin
draft: false
tags:
- Miscellaneous
categories:
- misc
show_toc: false
aliases:
- /posts/conda-manage-binary-software/
- /en/posts/conda-manage-binary-software/
abbrlink: conda-manage-binary-software
description: A Conda environment can hold compiled programs as well as Python packages.
---

A Conda environment can hold compiled programs as well as Python packages. This is useful on a shared server when a tool is missing from the system path.

## Install into a separate environment

With Conda initialized in your shell, create a named environment and install a concrete example from conda-forge.

```sh
conda create -n cli-tools -c conda-forge ripgrep
conda activate cli-tools
command -v rg
rg --version
```

Activation puts the environment's executable directory on the search path. For a single invocation, `conda run -n cli-tools rg --version` works without changing the active shell.

## Manage the installation

Use `conda install -n cli-tools conda-forge::jq` to add another binary, `conda list -n cli-tools` to inspect versions, and `conda deactivate` to leave the environment. The available builds depend on the operating system and CPU architecture. A user environment cannot replace host drivers or grant system privileges.

See the [Conda environment guide](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html).

## Related reading

- [Installing Miniconda as a regular user](https://zhuanlan.zhihu.com/p/688624885) (in Chinese)
