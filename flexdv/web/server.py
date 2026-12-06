"""Tiny asyncio HTTP server for the configuration page (no extra packages).

GET  /               the page
GET  /api/config     configuration (hotspot password never sent back)
GET  /api/lists/dmr/<brandmeister|tgif>  servers and talkgroups for the pulldowns
GET  /api/lists/<dstar|ysf|nxdn|p25|m17>     reflectors (own table + published host files)
GET  /api/lists/dstar_link               everything a D-STAR repeater can link by URCALL (REF/XRF/DCS/XLX)
GET  /api/heard        stations heard (all modes) + user database status
POST /api/userdb/update  download the RadioID user database now
POST /api/config     save changes, re-link the network
GET  /api/backup     download every setting (passwords included) as a JSON file
POST /api/restore    replace every setting from such a file, then apply them
GET  /api/status     live status: radio, active mode, last heard, AMBE, network
POST /api/ambe/rescan  look for the AMBE stick again
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

log = logging.getLogger("flexdv.web")
PAGE = Path(__file__).with_name("index.html")


class WebServer:
    def __init__(self, app, host: str = "0.0.0.0", port: int = 8017):
        self.app, self.host, self.port = app, host, port

    async def start(self) -> None:
        srv = await asyncio.start_server(self._handle, self.host, self.port)
        log.info("configuration page on http://<this-host>:%d/", self.port)
        self._srv = srv

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
            lines = head.decode("latin-1").split("\r\n")
            method, path, _ = lines[0].split(" ", 2)
            headers = {k.lower(): v.strip() for k, _, v in (l.partition(":") for l in lines[1:] if l)}
            body = b""
            n = int(headers.get("content-length", "0") or 0)
            if n > 1_000_000:
                return await self._send(writer, 413, {"error": "too large"})
            if n:
                body = await reader.readexactly(n)
            if method == "GET" and path.split("?")[0] == "/api/ambe-stream":
                return await self._ambe_stream(reader, writer, writer.get_extra_info("peername"))
            await self._route(writer, method, path.split("?")[0], body)
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, ValueError, ConnectionError):
            pass
        except Exception:
            log.exception("web request failed")
            await self._send(writer, 500, {"error": "internal error"})
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def _ambe_stream(self, reader, writer, peer) -> None:
        """Raw DV3000 packets both ways: lets FlexDV on a Pi use the stick in the radio."""
        from ..ambe import dv3000
        app = self.app
        if not app.relay_enabled():
            return await self._send(writer, 403, {"error": "this FlexDV is not an AMBE relay"})
        dev = await asyncio.get_running_loop().run_in_executor(None, app.ctx.ambe.locate)
        if dev is None or getattr(dev.t, "kind", "") != "usb":
            return await self._send(writer, 503, {"error": "no AMBE stick on this FlexDV's USB"})
        writer.write(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: flexdv-ambe\r\nConnection: Upgrade\r\n\r\n")
        await writer.drain()
        who = f"{peer[0] if peer else '?'} (tunnel)"
        log.info("AMBE relay: %s connected", who)
        loop = asyncio.get_running_loop()
        buf = bytearray()
        try:
            while True:
                chunk = await reader.read(4096)
                if not chunk:
                    break
                buf.extend(chunk)
                for pk in dv3000.split_packets(buf):
                    app.ctx.ambe.clients[who] = __import__("time").time()
                    r = await loop.run_in_executor(None, app.ctx.ambe.relay, pk)
                    if r:
                        writer.write(r)
                        await writer.drain()
        except ConnectionError:
            pass
        log.info("AMBE relay: %s disconnected", who)

    async def _route(self, w, method: str, path: str, body: bytes) -> None:
        app = self.app
        if method == "GET" and path in ("/", "/index.html"):
            return await self._send(w, 200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if method == "GET" and path == "/api/config":
            return await self._send(w, 200, app.config.public())
        if method == "GET" and path == "/api/heard":
            d = app.ctx.heard.describe() if app.ctx.heard else {"now": [], "log": []}
            d["db"] = app.userdb.status() if getattr(app, "userdb", None) else None
            return await self._send(w, 200, d)
        if method == "POST" and path == "/api/heard/clear":
            if app.ctx.heard:
                app.ctx.heard.clear()
            return await self._send(w, 200, {"ok": True})
        if method == "POST" and path == "/api/userdb/update":
            if not getattr(app, "userdb", None):
                return await self._send(w, 503, {"error": "no user database"})
            started = app.userdb.update_async(reason="requested on the page")
            return await self._send(w, 200, {"started": started, **app.userdb.status()})
        if method == "GET" and path in ("/api/lists/dstar", "/api/lists/ysf", "/api/lists/nxdn", "/api/lists/m17",
                                        "/api/lists/p25",
                                        "/api/lists/dstar_link"):
            mode = path.rsplit("/", 1)[1]
            own = app.ctx.config.get(mode.split("_")[0], "reflectors") or []
            return await self._send(w, 200, app.ctx.net.lists().reflectors(mode, own))
        if method == "GET" and path in ("/api/lists/dmr/brandmeister", "/api/lists/dmr/tgif"):
            lists = app.ctx.net.lists()
            return await self._send(w, 200, lists.dmr(path.rsplit("/", 1)[1]))
        if method == "POST" and path == "/api/config":
            try:
                data = json.loads(body or b"{}")
            except json.JSONDecodeError:
                return await self._send(w, 400, {"errors": ["bad JSON"]})
            errors = app.config.update(data)
            if errors:
                return await self._send(w, 400, {"errors": errors})
            await app.config_saved()
            return await self._send(w, 200, {"ok": True, "config": app.config.public()})
        if method == "GET" and path == "/api/backup":
            import socket
            import time as _t
            b = app.config.backup()
            name = f"flexdv-backup-{socket.gethostname()}-{_t.strftime('%Y%m%d-%H%M')}.json"
            return await self._send(w, 200, json.dumps(b, indent=2).encode(), "application/json",
                                    extra=f"Content-Disposition: attachment; filename={name}\r\n")
        if method == "POST" and path == "/api/restore":
            try:
                data = json.loads(body or b"{}")
            except json.JSONDecodeError:
                return await self._send(w, 400, {"errors": ["That file is not a FlexDV backup (not JSON)."]})
            errors = app.config.restore(data)
            if errors:
                return await self._send(w, 400, {"errors": errors})
            made = data.get("created", "") if isinstance(data, dict) else ""
            log.info("settings restored from a backup%s", f" made {made}" if made else "")
            await app.config_saved()
            return await self._send(w, 200, {"ok": True, "created": made, "config": app.config.public()})
        if method == "GET" and path == "/api/status":
            return await self._send(w, 200, app.status())
        if method == "POST" and path == "/api/ambe/rescan":
            await asyncio.get_running_loop().run_in_executor(None, app.rescan_ambe)
            return await self._send(w, 200, app.status()["ambe"])
        if method == "GET" and path == "/api/log":
            return await self._send(w, 200, "\n".join(app.log_lines).encode(), "text/plain; charset=utf-8")
        if method == "POST" and path == "/api/capture":
            try:
                secs = float(json.loads(body or b"{}").get("seconds", 5))
            except (ValueError, json.JSONDecodeError):
                secs = 5.0
            return await self._send(w, 200, await app.capture(secs))
        if method == "POST" and path == "/api/rawcapture":
            return await self._send(w, 200, await app.raw_capture(3))
        if method == "GET" and path == "/api/rawcapture.zip":
            if not app.last_raw:
                return await self._send(w, 404, {"error": "no raw capture yet"})
            return await self._send(w, 200, app.last_raw, "application/zip",
                                    extra="Content-Disposition: attachment; filename=flexdv-packets.zip\r\n")
        if method == "GET" and path == "/api/capture.wav":
            if not app.last_capture:
                return await self._send(w, 404, {"error": "no capture yet"})
            return await self._send(w, 200, app.last_capture, "audio/wav",
                                    extra="Content-Disposition: attachment; filename=flexdv-rx-capture.wav\r\n")
        if method == "GET" and path == "/api/capture-decoded.wav":
            if not app.last_capture_out:
                return await self._send(w, 404, {"error": "no decoded audio in the last capture"})
            return await self._send(w, 200, app.last_capture_out, "audio/wav",
                                    extra="Content-Disposition: attachment; filename=flexdv-decoded-audio.wav\r\n")
        await self._send(w, 404, {"error": "not found"})

    async def _send(self, w, code: int, payload, ctype: str = "application/json", extra: str = "") -> None:
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 413: "Too Large", 500: "Error"}.get(code, "")
        w.write(f"HTTP/1.1 {code} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {len(data)}\r\n"
                f"Cache-Control: no-store\r\n{extra}Connection: close\r\n\r\n".encode() + data)
        await w.drain()
