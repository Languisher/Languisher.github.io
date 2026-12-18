---
url: /blog/misc/forward-reverse-proxy/
title: Forward and Reverse Proxies
content_lang: en
date: '2026-06-18T13:11:40.906Z'
author: Nan Lin
draft: false
tags:
- Miscellaneous
- Proxy
categories:
- misc
show_toc: true
aliases:
- /posts/forward-reverse-proxy/
- /en/posts/forward-reverse-proxy/
abbrlink: forward-reverse-proxy
description: A forward proxy acts for clients reaching other servers.
---

A forward proxy acts for clients reaching other servers. A reverse proxy receives requests on behalf of an upstream service. The distinction depends on whose side the proxy represents.

![The proxy can sit at the client's exit or at a service's entry point.](/media/posts/misc/Attachments/Pasted%20image%2020260618152258.png)

## A forward proxy

A package manager is configured to contact an organization’s HTTP proxy. For an HTTPS destination it can request a tunnel with CONNECT. In the ordinary tunnel case, the client still negotiates TLS with the destination. The proxy controls which connections it will open.

## A reverse proxy

A browser requests a public service URL. The service's reverse proxy accepts that connection, selects a backend, and forwards the request. It can terminate TLS, distribute work, and cache eligible responses. The browser does not need the backend's address.

## Why the name matters

An SSH remote port forward describes where a listening socket is created. It can carry traffic for either kind of proxy. In [the remote development example](/blog/misc/reverse-proxy/), the listener sits on the remote host while the HTTP proxy acts for a client running there.
