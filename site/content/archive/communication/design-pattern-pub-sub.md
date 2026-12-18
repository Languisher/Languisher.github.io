---
url: /blog/communication/design-pattern-pub-sub/
title: Choosing a ZeroMQ Messaging Pattern
content_lang: en
date: '2026-05-19T10:12:28.380Z'
author: Nan Lin
draft: false
tags:
- Communication
categories:
- communication
- ai-infra
show_toc: true
aliases:
- /posts/design-pattern-pub-sub/
- /en/posts/design-pattern-pub-sub/
abbrlink: design-pattern-pub-sub
description: Which peers need a copy of the message, and does the sender expect an answer? Those two questions distinguish the common ZeroMQ socket patterns.
---

Which peers need a copy of the message, and does the sender expect an answer? Those two questions distinguish the common ZeroMQ socket patterns.

## Request and reply

A default REQ socket sends one request and waits for one reply. A REP socket receives before sending. With a single REQ socket, three independent tasks still wait in sequence. This makes request matching straightforward but limits concurrency. See [the PyZMQ example](/blog/communication/python-zmq/).

## Publish and subscribe

A publisher sends updates to subscribers whose filters match the message prefix. A subscriber must set a subscription, even if the prefix is empty. A newly connected subscriber can miss messages before its subscription takes effect. Slow subscribers can lose updates. Use a snapshot or replay mechanism if clients need complete state.

## Push and pull

PUSH distributes tasks among available PULL peers. One task goes to one worker. A worker can push its result to a separate collector. This pattern suits a pipeline, but the queue alone does not acknowledge completed work or guarantee exactly-once processing.

## ROUTER and DEALER

A DEALER can have several requests in flight. A ROUTER receives a routing identity with the message and uses the identity on outgoing messages to select a connection. Add a request ID when several replies can arrive out of order on one connection.

```text
client A, request 1     worker 1     finishes second
client A, request 2     worker 2     finishes first
client A, request 3     worker 3     finishes third
```

A broker must still track available workers, preserve the routing envelope, and match responses. A connection identity identifies the peer. The request ID distinguishes its three tasks. Concurrency comes from the workers and outstanding requests, so changing socket types alone cannot parallelize a serial handler.

See the [libzmq socket reference](https://libzmq.readthedocs.io/en/latest/zmq_socket.html) for queue limits and behavior under backpressure.
