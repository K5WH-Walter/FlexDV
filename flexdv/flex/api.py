"""SmartSDR TCP API client (port 4992) for a waveform.

Protocol: radio sends  V<version>, H<handle>, R<seq>|<hex code>|<msg>,
S<handle>|<status>.  We send  C<seq>|<command>\\n.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable

log = logging.getLogger("flexdv.api")

API_PORT = 4992
StatusHandler = Callable[[str, str, dict], None]


def parse_kv(text: str, sep: str = " ") -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in text.split(sep):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip()] = v.strip()
    return out


class FlexApi:
    def __init__(self, host: str, port: int = API_PORT):
        self.host, self.port = host, port
        self.handle: int | None = None
        self.version: str | None = None
        self._seq = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._status_handlers: list[StatusHandler] = []
        self.status_client: int | None = None
        self.connected = asyncio.Event()
        self._closed = False

    def on_status(self, fn: StatusHandler) -> None:
        self._status_handlers.append(fn)

    async def connect(self) -> None:
        self._reader, self._writer = await asyncio.open_connection(self.host, self.port)
        asyncio.create_task(self._read_loop())
        asyncio.create_task(self._ping_loop())
        await asyncio.wait_for(self.connected.wait(), timeout=10)

    async def close(self) -> None:
        self._closed = True
        if self._writer:
            self._writer.close()

    async def command(self, cmd: str, timeout: float = 5.0) -> tuple[int, str]:
        if not self._writer:
            raise ConnectionError("not connected")
        self._seq += 1
        seq = self._seq
        fut = asyncio.get_running_loop().create_future()
        self._pending[seq] = fut
        log.debug(">> C%d|%s", seq, cmd)
        self._writer.write(f"C{seq}|{cmd}\n".encode())
        await self._writer.drain()
        try:
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            self._pending.pop(seq, None)
            log.warning("timeout waiting for reply to %r", cmd)
            return 0xFFFFFFFF, "timeout"

    def send_nowait(self, cmd: str) -> Awaitable[tuple[int, str]]:
        return asyncio.ensure_future(self.command(cmd))

    async def _ping_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(10)
            if self.connected.is_set():
                await self.command("ping")

    async def _read_loop(self) -> None:
        assert self._reader
        try:
            while True:
                line = await self._reader.readline()
                if not line:
                    break
                self._dispatch(line.decode("ascii", "replace").rstrip("\r\n"))
        finally:
            log.error("radio API connection closed")
            self.connected.clear()
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_result((0xFFFFFFFF, "disconnected"))

    def _dispatch(self, line: str) -> None:
        if not line:
            return
        kind, body = line[0], line[1:]
        if kind == "V":
            self.version = body
        elif kind == "H":
            self.handle = int(body, 16)
            self.connected.set()
        elif kind == "R":
            parts = body.split("|", 2)
            seq = int(parts[0])
            code = int(parts[1], 16) if len(parts) > 1 and parts[1] else 0
            msg = parts[2] if len(parts) > 2 else ""
            fut = self._pending.pop(seq, None)
            if fut and not fut.done():
                fut.set_result((code, msg))
            if code:
                log.warning("command %d failed: %08x %s", seq, code, msg)
        elif kind == "S":
            client, _, status = body.partition("|")
            # the handle of the client whose command caused this status (0 = the radio itself)
            try:
                self.status_client = int(client, 16)
            except ValueError:
                self.status_client = None
            name, _, rest = status.partition(" ")
            sep = "#" if name == "gps" else " "
            obj = ""
            if name in ("slice", "stream", "client"):
                obj, _, rest = rest.partition(" ")
            elif name == "display":                 # "display pan 0x40000000 center=..."
                sub, _, rest = rest.partition(" ")
                obj, _, rest = rest.partition(" ")
                name = sub                          # -> name "pan" / "waterfall", obj = id
            kv = parse_kv(rest, sep)
            if name == "client":                    # "client 0x1234 connected program=..." / "... disconnected"
                kv["state"] = rest.split(" ", 1)[0]
            for fn in self._status_handlers:
                try:
                    fn(name, obj, kv)
                except Exception:  # never let a handler kill the reader
                    log.exception("status handler failed")
        elif kind == "M":
            log.info("radio message: %s", body)
