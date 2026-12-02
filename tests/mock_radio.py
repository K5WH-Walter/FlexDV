"""A fake FlexRadio: enough of the SmartSDR TCP API and VITA audio to test the waveform."""
from __future__ import annotations

import asyncio

import numpy as np

from flexdv.flex import vita


class MockRadio:
    def __init__(self):
        self.commands: list[str] = []
        self.writer = None
        self.waveforms: dict[str, dict] = {}
        self.next_sid = 0x10
        self.udp_port = None
        self.received: dict[int, list[np.ndarray]] = {}
        self.vita_transport = None
        self.stream_create_delay = 0.0

    async def start(self):
        self.server = await asyncio.start_server(self._client, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        loop = asyncio.get_running_loop()
        self.vita_transport, _ = await loop.create_datagram_endpoint(lambda: _Vita(self), local_addr=("127.0.0.1", 0))
        self.vita_port = self.vita_transport.get_extra_info("sockname")[1]

    async def _client(self, reader, writer):
        self.writer = writer
        writer.write(b"V1.4.0.0\nH1A2B3C4D\n")
        while True:
            line = await reader.readline()
            if not line:
                return
            seq, _, cmd = line.decode().strip()[1:].partition("|")
            self.commands.append(cmd)
            reply = ""
            if cmd.startswith("waveform create"):
                name = cmd.split("name=")[1].split()[0]
                ids = {k: 0x81000000 | self._sid(k) for k in ("rx_stream_in_id", "tx_stream_in_id")}
                ids["tx_stream_in_id"] |= 1   # bit 0 set = mic audio
                ids["rx_stream_out_id"] = 0x04000000 | self._sid("o")
                ids["tx_stream_out_id"] = 0x04000000 | self._sid("o") | 1
                self.waveforms[name] = ids
                reply = " ".join(f"{k}=0x{v:08x}" for k, v in ids.items())
            elif "udpport=" in cmd:
                self.udp_port = int(cmd.split("udpport=")[1])
            elif cmd.startswith("client udpport "):
                self.client_udpport = int(cmd.split()[-1])
            elif cmd.startswith("display pan c "):
                reply = "0x40000001"
            elif cmd.startswith("stream create type=dax_iq"):
                if self.stream_create_delay:
                    await asyncio.sleep(self.stream_create_delay)   # the FLEX-8000 has been this slow
                reply = "0x20000004"
                self.dax_stream = 0x20000004
            writer.write(f"R{seq}|0|{reply}\n".encode())

    def send_daxiq(self, iq: np.ndarray, port: int, seq: int):
        """DAX IQ: little-endian float32 I/Q pairs (as measured by M0LTE)."""
        import struct
        payload = np.empty(len(iq) * 2, dtype="<f4")
        payload[0::2], payload[1::2] = iq.real, iq.imag
        body = payload.tobytes()
        hdr = struct.pack(">BBHIQIQ", 0x18, 0x60 | (seq & 0xF), (28 + len(body)) // 4, self.dax_stream,
                          (0x001C2D << 32) | 0x534C02E3, 0, 0)
        self.vita_transport.sendto(hdr + body, ("127.0.0.1", port))

    def _sid(self, _k):
        self.next_sid += 2
        return self.next_sid

    def status(self, text: str):
        self.writer.write(f"S1A2B3C4D|{text}\n".encode())

    def send_audio(self, stream_id: int, samples: np.ndarray, waveform_port: int):
        pk = vita.AudioPacketizer(stream_id).build(samples)
        # mark it as waveform-in for the waveform's filter
        self.vita_transport.sendto(pk, ("127.0.0.1", waveform_port))


class _Vita(asyncio.DatagramProtocol):
    def __init__(self, radio):
        self.radio = radio

    def datagram_received(self, data, addr):
        pk = vita.parse(data)
        if pk:
            self.radio.received.setdefault(pk.stream_id, []).append(pk.mono())
