"""A tiny local HTTPS proxy that connects over IPv4 only.

Some full-tunnel VPNs (UVA's Cisco client, for one) accept IPv6 connections and then drop them,
so Tailscale thinks it's connected and never falls back to IPv4. scripts/mac.sh points Tailscale
at this proxy (HTTPS_PROXY) so it always goes over IPv4. Listens on 127.0.0.1 only.
Usage: python v4proxy.py PORT
"""

import asyncio
import socket
import sys


async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        head = await reader.readuntil(b"\r\n\r\n")
        method, target, _ = head.split(b"\r\n", 1)[0].decode().split(" ", 2)
        if method != "CONNECT":
            writer.write(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
            return writer.close()
        host, port = target.rsplit(":", 1)
        up_r, up_w = await asyncio.wait_for(
            asyncio.open_connection(host.strip("[]"), int(port), family=socket.AF_INET), 15)
    except Exception:
        writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
        return writer.close()
    writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
    await writer.drain()
    await asyncio.gather(pipe(reader, up_w), pipe(up_r, writer))


async def main(port: int) -> None:
    server = await asyncio.start_server(handle, "127.0.0.1", port)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1])))
