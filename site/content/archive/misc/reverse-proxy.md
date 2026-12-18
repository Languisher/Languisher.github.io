---
url: /blog/misc/reverse-proxy/
title: Using a Local HTTP Proxy from a Remote Development Host
content_lang: en
date: '2026-05-01T12:04:46.686Z'
author: Nan Lin
draft: false
tags:
- Miscellaneous
categories:
- misc
show_toc: true
aliases:
- /posts/reverse-proxy/
- /en/posts/reverse-proxy/
lastmod: '2026-05-02T10:42:13.000Z'
abbrlink: reverse-proxy
description: A remote development environment may need an approved HTTP proxy to download model files, source packages, or dependencies.
---

A remote development environment may need an approved HTTP proxy to download model files, source packages, or dependencies. When the proxy runs on your workstation and the server permits remote forwarding, SSH can connect a loopback listener on the server to that local proxy.

![The remote client reaches the workstation's proxy through a forwarded port.](/media/posts/misc/Attachments/reverse-proxy-config.png)

## Trace the two loopback addresses
```
remote server
   ↓ (HTTP Proxy)
127.0.0.1:17899 (remote)
   ↓ (SSH RemoteForward)
127.0.0.1:7890 (local)
   ↓ (proxy-py)
Internet
```

Here `127.0.0.1:17899` belongs to the remote host. The SSH client connects to `127.0.0.1:7890` on the workstation. The proxy then opens the outbound connection.

## Start the local endpoint

If you already run an approved local HTTP proxy, use its listening port. The original example uses proxy.py on the workstation.

```sh
uvx --from proxy-py proxy \
    --hostname 127.0.0.1 \
    --port 7890
```

Keep the process in the foreground while testing. A dedicated terminal or a terminal multiplexer makes it easy to stop.

## Forward the remote port

With an existing SSH host entry named `remoteMachine`, open a separate connection from the workstation.

```sh
ssh -N -o ExitOnForwardFailure=yes \
    -R 127.0.0.1:17899:127.0.0.1:7890 remoteMachine
```

The equivalent persistent setting is `RemoteForward 127.0.0.1:17899 127.0.0.1:7890` in that host's SSH configuration. The [OpenSSH manual](https://man.openbsd.org/ssh_config) explains the listening side and destination. Use this only where the network policy permits it. Other users on a shared host may also reach a loopback listener.

## Limit the proxy settings to one command

On the server, use a subshell so the previous environment returns automatically.

```sh
(
    export http_proxy=http://127.0.0.1:17899
    export https_proxy="$http_proxy"
    export no_proxy=localhost,127.0.0.1,::1
    curl -I https://pypi.org/
)
```

The proxy URL uses HTTP even for an HTTPS destination because it describes the connection to the proxy. The destination still uses TLS. Stop the forwarding session and the local proxy when finished.
