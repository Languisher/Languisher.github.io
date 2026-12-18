---
url: /blog/cs-basics/git-basics-1/
title: Git Objects, Snapshots, and References
content_lang: en
date: '2026-03-24T19:37:40.472Z'
author: Nan Lin
draft: false
tags:
- Git
categories:
- misc
show_toc: true
aliases:
- /posts/git-basics-1/
- /en/posts/git-basics-1/
lastmod: '2026-04-10T11:11:30.472Z'
abbrlink: git-basics-1
description: Two commits can contain the same files yet have different IDs.
---

Two commits can contain the same files yet have different IDs. The tree identifies the snapshot. The commit also records how that snapshot fits into history.

## Blobs and trees

A blob contains file bytes. A tree associates entry names and modes with object IDs. An entry can point to a blob, a subtree, or, for a submodule, a commit. The filename belongs to the tree entry, so two filenames with identical contents can refer to the same blob.

![A directory snapshot points to a tree of entries.](/media/posts/cs-basics/Attachments/TreeBlob3.png)

![An unchanged subtree can be shared by multiple snapshots.](/media/posts/cs-basics/Attachments/TreeBlob.png)

Git hashes the serialized object, including its type and size header. Repository format determines the hash algorithm. Packfiles may store deltas to save space even though the object model presents complete snapshots.

## Commits and ancestry

A commit records a root tree, parent IDs, author and committer information, and a message. The first commit has no parents. A merge usually has two. Parent links point into the past and form a directed acyclic graph.

![A commit joins snapshot data with history.](/media/posts/cs-basics/Attachments/GitCommit.png)

![Changing one file replaces its blob and the trees along its path.](/media/posts/cs-basics/Attachments/TreeBlob2.png)

## Branches and HEAD

A branch is a movable reference to a commit. `HEAD` usually refers to the current branch. In detached mode it points directly at a commit. A lightweight tag is a reference, while an annotated tag has a separate tag object.

![A symbolic HEAD follows the current branch.](/media/posts/cs-basics/Attachments/GitHEAD.png)

## Inspect a repository

```sh
git cat-file -p HEAD
git ls-tree HEAD
git rev-parse HEAD
git symbolic-ref --short HEAD
```

The first command shows the commit, the second lists its root tree, and the third resolves the current commit ID. The last reports the branch when HEAD is symbolic and exits unsuccessfully in detached mode.

The working directory, index, and commit can all contain different versions of a file. `git add` updates the index. A standard commit records a snapshot from that index, so later unstaged edits stay out of it. See [Git Internals on objects](https://git-scm.com/book/en/v2/Git-Internals-Git-Objects).

## Related reading

- [Version Control and Git](https://missing.csail.mit.edu/2026/version-control/)
- [Part 2: Blobs and trees](https://alexwlchan.net/a-plumbers-guide-to-git/2-blobs-and-trees/)
- [Git from the bits and pieces, beyond the basics — Part 1](https://medium.com/swlh/git-from-the-bits-and-pieces-beyond-the-basics-part-1-aca2d02d360b)
