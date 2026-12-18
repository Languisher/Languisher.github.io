---
url: /blog/communication/python-zmq/
title: Request and Reply with PyZMQ
content_lang: en
date: '2026-05-19T11:30:48.882Z'
author: Nan Lin
draft: false
tags:
- Python
- Communication
categories:
- communication
- ai-infra
show_toc: true
aliases:
- /posts/python-zmq/
- /en/posts/python-zmq/
abbrlink: python-zmq
description: ZeroMQ exposes message-oriented sockets.
---

ZeroMQ exposes message-oriented sockets. A context manages shared resources such as background I/O threads. A socket chooses a communication pattern and uses `bind` or `connect` to attach to an endpoint.
```
Process
 └── Context
      └── Socket
           └── bind/connect
```

A process can reuse a context across threads. Ordinary REQ and REP sockets should each have a single owning thread. The endpoint that binds listens at a known address. The socket type sets the send and receive order independently of who binds.

## A local exchange

Install `pyzmq` in the Python environment. Run this server first. It receives one message and replies before waiting for another.

```python
import zmq

with zmq.Context() as ctx, ctx.socket(zmq.REP) as server:
    server.bind("tcp://127.0.0.1:5555")
    while True:
        request = server.recv()
        print("received", request)
        server.send(b"ok")
```

Run the client in a second terminal.

```python
import zmq

with zmq.Context() as ctx, ctx.socket(zmq.REQ) as client:
    client.connect("tcp://127.0.0.1:5555")
    client.send(b"hello")
    print(client.recv().decode())
```

The server prints the received bytes and the client prints `ok`. A successful send can mean the local queue accepted the message. Receiving the reply confirms that the server reached its reply step. A production client also needs a timeout and a policy for ambiguous outcomes.

The [ZeroMQ Guide](https://zguide.zeromq.org/docs/chapter1/) introduces the underlying patterns.
