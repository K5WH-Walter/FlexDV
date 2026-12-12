import asyncio
import time
import os
os.environ.setdefault("FLEXDV_NO_USERDB_UPDATE", "1")   # no downloads from the tests
import hashlib
import os
import socket
import struct
import threading

import numpy as np
import pytest

os.environ.setdefault("LIBM17", "/home/claude/ref/libm17/build/libm17.so")

from flexdv.ambe import dv3000
from flexdv.config import Config
from flexdv.modes import m17lib
from flexdv.modes.m17 import M17Engine
from flexdv.net.brandmeister import Brandmeister, build_rptc, dmr_burst_ambe
from flexdv.net.m17_reflector import M17Reflector
from flexdv.waveform import Waveform, WaveformContext
from tests.mock_radio import MockRadio


@pytest.fixture
def cfg(tmp_path):
    c = Config(tmp_path / "cfg.json")
    c.update({"station": {"callsign": "K5WH"}})
    return c


# ---------------- config ----------------
def test_password_never_leaves(cfg):
    assert cfg.update({"dmr": {"network": {"password": "s3cret"}}}) == []
    pub = cfg.public()
    assert pub["dmr"]["network"]["password"] == "" and pub["dmr"]["network"]["password_set"]
    # saving the page with a blank password keeps the stored one
    cfg.update({"dmr": {"network": {"password": "", "password_set": True, "master": "x"}}})
    assert cfg.get("dmr", "network", "password") == "s3cret"
    assert oct(os.stat(cfg.path).st_mode & 0o777) == "0o600"


def test_validation(cfg):
    assert cfg.update({"dmr": {"rf": {"timeslot": 3}}})
    assert cfg.update({"station": {"dmr_id": 12}})
    assert cfg.update({"m17": {"operation": "bogus"}})
    assert not cfg.update({"dmr": {"rf": {"timeslot": 1, "talkgroup": 3148}}})


# ---------------- AMBE ----------------
class FakeAmbeServer(threading.Thread):
    """Answers like a DV3000 behind AMBEserver."""

    def __init__(self):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.ratep = None

    def run(self):
        while True:
            data, addr = self.sock.recvfrom(1024)
            t = data[3]
            if t == dv3000.TYPE_CTRL:
                f = data[4]
                if f == dv3000.F_RESET:
                    out = dv3000.packet(0, bytes([dv3000.F_READY]))
                elif f == dv3000.F_PRODID:
                    out = dv3000.packet(0, bytes([f]) + b"AMBE3000R\x00")
                elif f == dv3000.F_VERSTRING:
                    out = dv3000.packet(0, bytes([f]) + b"V120.E100\x00")
                else:
                    if f == dv3000.F_RATEP:
                        self.ratep = data[5:17]
                    out = dv3000.packet(0, bytes([f, 0]))
            elif t == dv3000.TYPE_SPEECH:
                out = dv3000.channel_packet(72, bytes(range(9)))
            else:
                out = dv3000.packet(dv3000.TYPE_SPEECH, bytes([0, 160]) + b"\x10\x00" * 160)
            self.sock.sendto(out, addr)


def test_dv3000_over_ambeserver():
    srv = FakeAmbeServer()
    srv.start()
    dev = dv3000.connect_network("127.0.0.1", srv.port)
    assert dev and dev.product == "AMBE3000R"
    dev.set_profile("DMR")
    assert srv.ratep == bytes.fromhex("0431 0754 2400 0000 0000 6F48")
    assert dev.encode(np.zeros(160)) == bytes(range(9))
    pcm = dev.decode(bytes(9))
    assert len(pcm) == 160 and abs(pcm[0] - 0.125) < 1e-6


def test_serial_resync():
    buf = bytearray(b"\x00\xff" + dv3000.packet(0, b"\x39") + dv3000.channel_packet(72, bytes(9))[:5])
    pk = dv3000.split_packets(buf)
    assert pk == [dv3000.packet(0, b"\x39")] and len(buf) == 5


# ---------------- DMR / Brandmeister ----------------
def test_dmr_burst_ambe_layout():
    f = [bytes([0xA0 + i] * 9) for i in range(3)]
    b = [int.from_bytes(x, "big") for x in f]
    sync = 0x755FD7DF75F7
    bits = (b[0] << 192) | ((b[1] >> 36) << 156) | (sync << 108) | ((b[1] & ((1 << 36) - 1)) << 72) | b[2]
    assert dmr_burst_ambe(bits.to_bytes(33, "big")) == f


class FakeMaster(asyncio.DatagramProtocol):
    def __init__(self, pw):
        self.pw, self.ok, self.steps = pw, False, []

    def connection_made(self, t):
        self.t = t

    def datagram_received(self, d, a):
        if d.startswith(b"RPTL"):
            self.steps.append("L"); self.t.sendto(b"RPTACK" + b"SALT", a)
        elif d.startswith(b"RPTK"):
            good = d[8:] == hashlib.sha256(b"SALT" + self.pw).digest()
            self.steps.append("K"); self.t.sendto(b"RPTACK" if good else b"MSTNAK", a)
        elif d.startswith(b"RPTC"):
            self.steps.append(len(d)); self.t.sendto(b"RPTACK", a)


def test_brandmeister_login():
    async def go():
        loop = asyncio.get_running_loop()
        t, m = await loop.create_datagram_endpoint(lambda: FakeMaster(b"hotspotpw"), local_addr=("127.0.0.1", 0))
        bm = Brandmeister("K5WH", 314123401, "hotspotpw", "127.0.0.1", t.get_extra_info("sockname")[1])
        await bm.start()
        for _ in range(50):
            await asyncio.sleep(0.02)
            if bm.state == "connected":
                break
        await bm.stop(); t.close()
        return bm.state, m.steps
    state, steps = asyncio.run(go())
    assert steps == ["L", "K", 302] and state == "disconnected"   # was connected, then closed
    assert len(build_rptc("K5WH", 1, 0, 0, 1, 0, 0, "Houston")) == 302


# ---------------- M17 reflector ----------------
class FakeMrefd(asyncio.DatagramProtocol):
    def __init__(self):
        self.got = []

    def connection_made(self, t):
        self.t = t

    def datagram_received(self, d, a):
        self.got.append(d)
        if d.startswith(b"CONN"):
            self.t.sendto(b"ACKN", a)
            lsf = m17lib.make_lsf("W5ABC", "M17-M17 A")
            body = b"M17 " + b"\x12\x34" + lsf.to_bytes()[:28] + b"\x80\x05" + bytes(16)
            self.t.sendto(body + struct.pack(">H", m17lib.crc(body)), a)


class Listener:
    def __init__(self):
        self.heard = []

    def net_voice(self, src, dst, fn, payload):
        self.heard.append((src, dst, fn))


def test_m17_reflector():
    async def go():
        loop = asyncio.get_running_loop()
        t, srv = await loop.create_datagram_endpoint(FakeMrefd, local_addr=("127.0.0.1", 0))
        cli = M17Reflector("K5WH", "M17-M17", "A", "127.0.0.1", t.get_extra_info("sockname")[1])
        cli.listener = Listener()
        await cli.start()
        await asyncio.sleep(0.1)
        cli.send_voice(7, m17lib.make_lsf("K5WH", "M17-M17 A"), 3, bytes(range(16)))
        await asyncio.sleep(0.1)
        state = cli.state
        await cli.stop(); t.close()
        return state, cli.listener.heard, srv.got
    state, heard, got = asyncio.run(go())
    assert state == "linked M17-M17 A"
    assert heard == [("W5ABC", "M17-M17 A", 0x8005)]
    pkt = [g for g in got if g.startswith(b"M17 ")][0]
    assert len(pkt) == 54 and m17lib.crc(pkt[:52]) == struct.unpack(">H", pkt[52:])[0]
    assert got[0][:4] == b"CONN" and got[0][-1:] == b"A"


# ---------------- end to end through a mock radio ----------------
def test_waveform_m17_over_mock_radio(cfg):
    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        eng = M17Engine(ctx)
        wf = Waveform(ctx, [eng], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        ids = radio.waveforms["FlexDV-M17"]
        radio.status("slice 0 mode=M17 tx=1 client_handle=0x1A2B3C4D RF_frequency=144.910000 agc_mode=med agc_threshold=65 in_use=1")
        await asyncio.sleep(0.1)
        radio.status("interlock state=PTT_REQUESTED source=SW tx_client_handle=0x1A2B3C4D")
        await asyncio.sleep(0.05)
        t = np.arange(180) / 24000
        n = 0
        for i in range(int(1.2 * 24000 / 180)):         # 1.2 s of 600 Hz tone on the mic
            radio.send_audio(ids["tx_stream_in_id"], 0.4 * np.sin(2 * np.pi * 600 * (t + n / 24000)), wf.udp_port)
            n += 180
            await asyncio.sleep(0.0075)
        radio.status("interlock state=UNKEY_REQUESTED tx_client_handle=0x1A2B3C4D")
        for _ in range(160):                                 # keep clocking packets to drain the tail
            radio.send_audio(ids["tx_stream_in_id"], np.zeros(180), wf.udp_port)
            await asyncio.sleep(0.0075)
        sent_after_tail = len(radio.received.get(ids["tx_stream_in_id"], []))
        for _ in range(40):                                  # radio still sending mic packets...
            radio.send_audio(ids["tx_stream_in_id"], np.zeros(180), wf.udp_port)
            await asyncio.sleep(0.0075)
        await asyncio.sleep(0.05)
        # ...but the waveform has gone quiet, which is what lets the radio unkey
        assert len(radio.received.get(ids["tx_stream_in_id"], [])) == sent_after_tail
        radio.status("interlock state=READY tx_client_handle=0x1A2B3C4D")
        await asyncio.sleep(0.1)
        await wf.stop()
        tx = np.concatenate(radio.received.get(ids["tx_stream_in_id"], [np.zeros(0)]))   # reply on the incoming id
        return radio, tx, eng
    radio, tx, eng = asyncio.run(go())
    assert any("underlying_mode=DIGU" in c for c in radio.commands)
    assert "filt 0 200 10000" in radio.commands              # slice filter opened on mode select
    assert "transmit set filter_low=100 filter_high=10000" in radio.commands   # global TX filter opened
    assert "slice set 0 xit_on=1 xit_freq=-5000" in radio.commands           # dial shows the channel
    assert "slice set 0 xit_on=0 xit_freq=0" in radio.commands               # operator's XIT restored
    assert "slice set 0 rit_on=1 rit_freq=-5000" in radio.commands           # waveform receive on the dial too
    assert "slice set 0 rit_on=0 rit_freq=0" in radio.commands               # operator's RIT restored
    assert "slice set 0 agc_mode=slow agc_threshold=0" in radio.commands     # no AGC pumping in pauses
    assert "slice set 0 agc_mode=med agc_threshold=65" in radio.commands     # operator's AGC restored
    assert any(c.startswith("transmit set filter_low=") and "10000" not in c for c in radio.commands)  # and restored
    assert not any("depth=8" in c or "low_cut" in c or "high_cut" in c for c in radio.commands)
    assert any(c.startswith("waveform set FlexDV-M17 udpport=") for c in radio.commands)
    assert len(tx) > 24000 and np.max(np.abs(tx)) > 0.1

    # tx holds the I channel of what we sent: a real FM signal at +5 kHz, which is
    # what a DIGU receiver hands back.  Decode it with a second engine.
    rx = M17Engine(WaveformContext(cfg))
    for i in range(0, len(tx), 180):
        rx.demodulate(rx.shape_rx(tx[i:i + 180]))
    assert rx.status.last_heard == "K5WH" and rx.status.last_heard_dest == "@ALL"
    assert len(rx.speaker) > 8000 * 3 * 0.8      # roughly a second of decoded audio at 24 kHz
    assert 0.6 < np.max(np.abs(tx)) < 0.8        # constant-envelope FM at amplitude 0.7

    # Weaker, with noise: still decodes
    rx2 = M17Engine(WaveformContext(cfg))
    noisy = 0.3 * tx + 0.02 * np.random.default_rng(3).standard_normal(len(tx)).astype(np.float32)
    for i in range(0, len(noisy), 180):
        rx2.demodulate(rx2.shape_rx(noisy[i:i + 180]))
    assert rx2.status.last_heard == "K5WH" and rx2.diag["frames_ok"] >= 25


def test_tx_watchdog_unkeys_a_stuck_radio(cfg):
    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        wf = Waveform(ctx, [M17Engine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        ids = radio.waveforms["FlexDV-M17"]
        radio.status("slice 0 mode=M17 tx=1 client_handle=0x1A2B3C4D RF_frequency=144.910000 in_use=1")
        await asyncio.sleep(0.1)
        radio.status("interlock state=PTT_REQUESTED source=SW tx_client_handle=0x1A2B3C4D")
        await asyncio.sleep(0.05)
        radio.status("interlock state=UNKEY_REQUESTED tx_client_handle=0x1A2B3C4D")
        for _ in range(int(5 / 0.0075)):                     # radio never reports READY
            radio.send_audio(ids["tx_stream_in_id"], np.zeros(180), wf.udp_port)
            await asyncio.sleep(0.0075)
        await wf.stop()
        return radio.commands, wf.transmitting
    cmds, transmitting = asyncio.run(go())
    assert "xmit 0" in cmds and not transmitting


def test_m17_tx_is_complex_fm_below_zero(cfg):
    """TX I/Q must be a negative-frequency FM signal (DIGU mirrors -f to slice + f)."""
    tx = M17Engine(WaveformContext(cfg))
    tx.start_tx()
    t = np.arange(160) / 8000
    for k in range(25):
        tx.encode_voice(0.3 * np.sin(2 * np.pi * 500 * (t + k * 0.02)))
    tx.end_tx()
    iq = np.concatenate([tx.tx_packet(np.zeros(180)) for _ in range(int(len(tx.modulator) / 180) + 2)])
    assert np.iscomplexobj(iq)
    spec = np.abs(np.fft.fft(iq)) ** 2
    f = np.fft.fftfreq(len(iq), 1 / 24000)
    neg = spec[(f < -500) & (f > -10000)].sum()
    pos = spec[(f > 500) & (f < 10000)].sum()
    assert neg > 100 * pos                                   # all energy on the negative side
    centroid = -np.sum(f[f < 0] * spec[f < 0]) / spec[f < 0].sum()
    assert 4000 < centroid < 6000                            # centred on the 5 kHz offset


def test_vita_iq_packing():
    from flexdv.flex import vita
    z = np.array([0.5 + 0.25j, -0.5 - 0.75j], dtype=np.complex64)
    pkt = vita.AudioPacketizer(0x81000005).build(z)
    words = np.frombuffer(pkt[vita.HEADER_SIZE:], dtype=">f4")
    assert list(words) == [0.5, 0.25, -0.5, -0.75]
    r = vita.AudioPacketizer(1).build(np.array([0.1, -0.2], dtype=np.float32))
    assert np.allclose(np.frombuffer(r[vita.HEADER_SIZE:], dtype=">f4"), [0.1, 0.1, -0.2, -0.2])


def test_tx_test_tone(cfg):
    cfg.update({"radio": {"tx_test": "tone1k", "tx_test_level": 0.5}})
    e = M17Engine(WaveformContext(cfg))
    x = np.concatenate([e.tx_packet(np.zeros(180)) for _ in range(40)])
    f = np.fft.rfftfreq(len(x), 1 / 24000)[np.argmax(np.abs(np.fft.rfft(x)))]
    assert abs(f - 1000) < 20 and abs(np.max(np.abs(x)) - 0.5) < 0.01
    cfg.update({"radio": {"tx_test": "off"}})


def test_raw_packet_capture(cfg):
    import io
    import zipfile
    from flexdv.main import App

    async def go():
        radio = MockRadio()
        await radio.start()
        app = App(cfg)
        app.waveform = Waveform(app.ctx, app.engines[:1], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await app.waveform.start()
        ids = radio.waveforms["FlexDV-M17"]
        radio.status("slice 0 mode=M17 tx=1 client_handle=0x1A2B3C4D RF_frequency=144.910000 in_use=1")
        await asyncio.sleep(0.1)

        async def feed():
            for _ in range(200):
                radio.send_audio(ids["rx_stream_in_id"], np.zeros(128), app.waveform.udp_port)
                await asyncio.sleep(0.005)
        task = asyncio.create_task(feed())
        res = await app.raw_capture(1.0)
        await task
        await app.waveform.stop()
        return res, app.last_raw
    res, blob = asyncio.run(go())
    assert res["ok"] and res["packets"] > 50
    z = zipfile.ZipFile(io.BytesIO(blob))
    txt = z.read("packets.txt").decode()
    assert " in  sid=" in txt and " out sid=" in txt and "bytes=1052" in txt


def test_m17_receive_via_daxiq(cfg):
    """DAX IQ from the operator's own panadapter (channel 4), channel 2 kHz off the
    pan centre, 48 kS/s little-endian -> shift, decimate, FM demod -> M17 heard."""
    cfg.update({"m17": {"rf": {"rx_source": "daxiq"}}})      # DAX IQ is opt-in
    from flexdv.dsp import FmSubcarrier

    src = M17Engine(WaveformContext(cfg))
    src.start_tx()
    t = np.arange(160) / 8000
    for k in range(30):
        src.encode_voice(0.3 * np.sin(2 * np.pi * 400 * (t + k * 0.02)))
    src.end_tx()
    bb = src.modulator.read(len(src.modulator), pad=False)
    # channel = dial 441.350 (XIT handles TX); pan centre 441.352 -> signal at -2 kHz in the IQ
    iq = FmSubcarrier(fc=2000.0, hz_per_unit=1600.0, fs=48000.0, amp=0.3).modulate_iq(np.repeat(bb, 2))
    rng = np.random.default_rng(9)
    iq = (iq + 0.01 * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq)))).astype(np.complex64)

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        eng = M17Engine(ctx)
        wf = Waveform(ctx, [eng], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=M17 tx=1 client_handle=0x1A2B3C4D RF_frequency=441.350000 "
                     "rxant=XVTB pan=0x40000000 in_use=1")
        await asyncio.sleep(0.3)
        note_before = wf.describe()["daxiq_note"]
        started_before = any(c.startswith("stream create") for c in radio.commands)
        radio.status("display pan 0x40000000 center=441.352000 daxiq_channel=4")
        for _ in range(50):
            await asyncio.sleep(0.02)
            if eng.external_rx:
                break
        for i, k in enumerate(range(0, len(iq), 256)):
            radio.send_daxiq(iq[k:k + 256], wf.udp_port, i)
            await asyncio.sleep(0.002)
        await asyncio.sleep(0.8)
        desc = wf.describe()
        await wf.stop()
        return radio.commands, eng, desc, note_before, started_before
    cmds, eng, desc, note_before, started_before = asyncio.run(go())
    assert "set DAX IQ channel 4" in note_before and not started_before   # waits for the operator
    assert "stream create type=dax_iq daxiq_channel=4" in cmds
    assert not any(c.startswith("display pan c") or c == "client gui" for c in cmds)   # never again
    assert abs(eng.iq_demod.offset_hz + 2000) < 1 and eng.iq_demod.little_endian is True
    assert desc["daxiq"]["packets"] > 100 and desc["daxiq_note"] == ""
    assert eng.status.last_heard == "K5WH", eng.diag
    assert eng.diag["frames_ok"] >= 15                          # 30 x 20 ms voice = 16 M17 frames sent
    assert "stream remove 0x20000004" in cmds


def test_second_slice_in_the_same_mode_becomes_the_split_pair(cfg):
    from flexdv.modes.dstar import DstarEngine
    cfg.update({"dstar": {"rf": {"access": "split"}}})
    """Two slices in one FlexDV mode = satellite split (v0.11): the TX slice is the uplink,
    the other the downlink.  Neither slice's mode is ever changed by FlexDV."""
    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeAmbe()
        wf = Waveform(ctx, [DstarEngine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=DSTR tx=1 client_handle=0x1A2B3C4D RF_frequency=441.35 in_use=1")
        await asyncio.sleep(0.1)
        radio.status("slice 2 mode=DSTR tx=0 client_handle=0x1A2B3C4D RF_frequency=441.40 in_use=1")
        await asyncio.sleep(0.2)
        active, before_stop = (wf.active_slice, wf.split_slice), list(radio.commands)
        await wf.stop()
        return before_stop, active
    cmds, active = asyncio.run(go())
    assert active == (2, 0)
    assert not any(c.startswith("slice set") and " mode=" in c for c in cmds)   # neither slice's mode is touched (agc_mode is fine)


def test_second_slice_without_split_access_is_left_alone(cfg):
    """Split is an explicit Access choice; otherwise FlexDV stays on its first slice."""
    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        wf = Waveform(ctx, [M17Engine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=M17 tx=1 client_handle=0x1A2B3C4D RF_frequency=441.35 in_use=1")
        await asyncio.sleep(0.1)
        radio.status("slice 2 mode=M17 tx=0 client_handle=0x1A2B3C4D RF_frequency=441.40 in_use=1")
        await asyncio.sleep(0.2)
        active = (wf.active_slice, wf.split_slice)
        await wf.stop()
        return active
    assert asyncio.run(go()) == (0, None)


@pytest.mark.parametrize("key,mode", [("m17", "M17"), ("ysf", "YSF"), ("nxdn", "NXDN"), ("p25", "P25"),
                                      ("dmr", "DMR")])
def test_every_mode_can_run_satellite_split(cfg, key, mode):
    """K5WH: satellite split for every mode, as for D-STAR."""
    from flexdv.modes.ambe_modes import ALL
    from flexdv.modes.p25 import P25Engine
    from flexdv.config import validate
    assert not validate({key: {"rf": {"access": "split"}}})
    cfg.update({key: {"rf": {"access": "split"}}})

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeDmrAmbe()
        engines = [e for e in [M17Engine(ctx), P25Engine(ctx)] + [c(ctx) for c in ALL] if e.config_key == key]
        wf = Waveform(ctx, engines, "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        name = wf.regs and next(iter(wf.regs))
        radio.status(f"slice 0 mode={name} tx=1 client_handle=0x1A2B3C4D RF_frequency=145.9 in_use=1")
        await asyncio.sleep(0.1)
        radio.status(f"slice 2 mode={name} tx=0 client_handle=0x1A2B3C4D RF_frequency=436.8 in_use=1")
        await asyncio.sleep(0.2)
        active, eng = (wf.active_slice, wf.split_slice), engines[0]
        fd = eng.full_duplex
        await wf.stop()
        return active, fd, eng
    active, fd, eng = asyncio.run(go())
    assert active == (2, 0) and fd
    if key == "dmr":
        assert not eng._repeater()                     # sent like simplex, not on a repeater's timing


def test_slow_stream_create_opens_exactly_one_stream(cfg):
    cfg.update({"m17": {"rf": {"rx_source": "daxiq"}}})      # DAX IQ is opt-in
    async def go():
        radio = MockRadio()
        radio.stream_create_delay = 7.0
        await radio.start()
        ctx = WaveformContext(cfg)
        eng = M17Engine(ctx)
        wf = Waveform(ctx, [eng], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=M17 tx=1 client_handle=0x1A2B3C4D RF_frequency=441.350000 pan=0x40000000 in_use=1")
        radio.status("display pan 0x40000000 center=441.355000 daxiq_channel=4")
        await asyncio.sleep(1.0)
        radio.status("display pan 0x40000000 center=441.355000 daxiq_channel=4")   # more status while pending
        await asyncio.sleep(7.0)
        running = eng.external_rx
        await wf.stop()
        return radio.commands, running
    cmds, running = asyncio.run(go())
    assert sum(c.startswith("stream create") for c in cmds) == 1 and running


def test_udpport_first_and_silent_daxiq_is_dropped(cfg):
    cfg.update({"m17": {"rf": {"rx_source": "daxiq"}}})      # DAX IQ is opt-in
    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        eng = M17Engine(ctx)
        wf = Waveform(ctx, [eng], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=M17 tx=1 client_handle=0x1A2B3C4D RF_frequency=441.350000 pan=0x40000000 in_use=1")
        radio.status("display pan 0x40000000 center=441.355000 daxiq_channel=4")
        await asyncio.sleep(10.0)                      # the mock never sends DAX IQ
        state = (eng.external_rx, wf.daxiq, wf.describe()["daxiq_note"])
        await wf.stop()
        return radio.commands, state
    cmds, (ext, rx, note) = asyncio.run(go())
    first_wf = next(i for i, c in enumerate(cmds) if c.startswith("waveform create"))
    assert cmds.index(f"client udpport {cmds[cmds.index(next(c for c in cmds if c.startswith('client udpport')))].split()[-1]}") < first_wf
    assert "stream remove 0x20000004" in cmds and not ext and rx is None and "no data" in note
    assert sum(c.startswith("stream create") for c in cmds) == 1


def test_borderline_frames_play_and_lost_frames_are_concealed(cfg):
    """Frames are played (no muting); a frame lost mid-transmission repeats the last 40 ms."""
    from flexdv.modes import m17 as m17mod
    src = M17Engine(WaveformContext(cfg))
    src.start_tx()
    t = np.arange(160) / 8000
    for k in range(10):
        src.encode_voice(0.3 * np.sin(2 * np.pi * 400 * (t + k * 0.02)))
    src.end_tx()
    bb = src.modulator.read(len(src.modulator), pad=False)
    e = M17Engine(WaveformContext(cfg))
    e.demodulate(bb)
    assert e.diag["frames_ok"] >= 5 and "frames_muted" not in e.diag
    assert float(np.max(np.abs(e.speaker.read(len(e.speaker), pad=False)))) > 0.01
    # now pretend frames after the first one fail the metric test
    e2 = M17Engine(WaveformContext(cfg))
    old = m17mod.ACCEPT_METRIC
    state = {"good": 0}
    real = m17mod.m17lib.decode_stream
    def flaky(p):
        r = real(p)
        if r[3] <= 5 and r[4] <= m17mod.ACCEPT_METRIC and state["good"] == 0:
            state["good"] = 1                      # let the first real frame through
            return r
        return (r[0], r[1], r[2], r[3], 10**9)     # every later frame is "lost"
    m17mod.m17lib.decode_stream = flaky
    try:
        e2.demodulate(bb)
    finally:
        m17mod.m17lib.decode_stream = real
        m17mod.ACCEPT_METRIC = old
    assert e2.diag["frames_ok"] == 1 and e2.diag.get("frames_concealed", 0) >= 1


def test_old_saved_daxiq_choice_is_migrated(tmp_path):
    import json
    p = tmp_path / "old.json"
    p.write_text(json.dumps({"station": {"callsign": "K5WH"}, "m17": {"rf": {"rx_source": "daxiq"}}}))
    c = Config(p)
    assert c.get("m17", "rf", "rx_source") == "waveform" and c.get("station", "callsign") == "K5WH"
    assert json.loads(p.read_text())["config_version"] == 3
    c.update({"m17": {"rf": {"rx_source": "daxiq"}}})          # a deliberate choice afterwards sticks
    assert Config(p).get("m17", "rf", "rx_source") == "daxiq"


def test_m17_callsign_plausibility():
    from flexdv.modes.m17 import plausible_call
    for good in ("K5WH", "N0CALL", "K5WH/P", "VK2ABC", "M17-USA"):
        assert plausible_call(good), good
    for bad in ("/P/XNO/DU", "XQVSDHLAM", "", "AB"):
        assert not plausible_call(bad), bad


def test_voice_gate_quiets_pauses_not_speech():
    import numpy as np
    from flexdv.dsp import VoiceGate
    rng = np.random.default_rng(1)
    t = np.arange(8000) / 8000
    speech = 0.1 * np.sin(2 * np.pi * 300 * t).astype(np.float32)
    pause = (0.003 * rng.standard_normal(16000)).astype(np.float32)
    x = np.concatenate([speech, pause, speech])
    g = VoiceGate(depth_db=20)
    y = np.concatenate([g(x[i:i + 320]) for i in range(0, len(x), 320)])
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
    assert abs(rms(y[:8000]) / rms(x[:8000]) - 1) < 0.01            # speech untouched
    assert rms(y[12000:24000]) < 0.15 * rms(x[12000:24000])           # pause ~20 dB down
    assert rms(y[-6000:]) > 0.95 * rms(x[-6000:])                     # reopens on speech


def test_voice_gate_survives_dropout_in_pause(monkeypatch):
    """A weak-signal dropout mid-pause must not make the gate treat noise as speech."""
    import time as _t
    import numpy as np
    from flexdv.dsp import VoiceGate
    clock = [1000.0]
    monkeypatch.setattr(_t, "monotonic", lambda: clock[0])
    rng = np.random.default_rng(2)
    speech = (0.1 * np.sin(2 * np.pi * 300 * np.arange(320) / 8000)).astype(np.float32)
    noise = lambda: (0.003 * rng.standard_normal(320)).astype(np.float32)
    g = VoiceGate(depth_db=40)
    for _ in range(25):
        clock[0] += 0.04; g(speech)
    for _ in range(25):
        clock[0] += 0.04; g(noise())
    clock[0] += 1.5                      # 1.5 s of failed frames, no audio at all
    out = [g(noise()) for _ in range(25) if not clock.__setitem__(0, clock[0] + 0.04)]
    rms = float(np.sqrt(np.mean(np.concatenate(out[-10:]) ** 2)))
    assert rms < 0.003 * 0.05
    # and a fresh over that starts with noise is also quiet
    g.reset()
    out = [g(noise()) for _ in range(25)]
    assert float(np.sqrt(np.mean(np.concatenate(out[-10:]) ** 2))) < 0.003 * 0.05


def test_voice_gate_holds_through_long_pause(monkeypatch):
    """Background noise ~22 dB under speech must stay quiet for 20 s of pause."""
    import time as _t
    import numpy as np
    from flexdv.dsp import VoiceGate
    clock = [0.0]
    monkeypatch.setattr(_t, "monotonic", lambda: clock[0])
    rng = np.random.default_rng(5)
    def blk(db):
        return (10 ** (db / 20) * np.sqrt(2) * np.sin(2 * np.pi * rng.uniform(200, 900) * np.arange(320) / 8000)).astype(np.float32)
    g = VoiceGate(depth_db=30)
    for _ in range(75):
        clock[0] += 0.04; g(blk(rng.uniform(-30, -18)))
    out = []
    for _ in range(500):
        clock[0] += 0.04; out.append(g(blk(-42 + rng.uniform(-4, 4))))
    late = np.concatenate(out[-100:])
    assert 10 * np.log10(np.mean(late ** 2)) < -42 - 25


# ---------------- D-STAR ----------------
# MMDVM's own txHeader() output (compiled from DStarTX.cpp) for MY K5WH/FLEX, UR CQCQCQ, DIRECT
MMDVM_HEADER_K5WH = bytes.fromhex(
    "80d37cf804c4c3810a4a14cab10b14ebb541b6612f64902d72b92a1b3fc13c99ff354485a582a8893d40760fb"
    "a7cac8e2b6c79d6d5e1c839def9cae8029d2fb5ea04b2722030951c61ad4614ad74a7e19ae4cd")


def test_dstar_header_matches_mmdvm_and_round_trips():
    import numpy as np
    from flexdv.modes import dstarlib as D
    h = D.Header(my1="K5WH", my2="FLEX")
    air = D.encode_header(h)
    assert np.array_equal(air, D.bits_lsb(MMDVM_HEADER_K5WH)[4:664])
    soft = 1.0 - 2.0 * air
    soft[::23] *= -1                                        # ~29 channel bit errors
    hb, _ = D.decode_header(soft)
    assert D.Header.crc_ok(hb) and D.Header.from_bytes(hb).my1 == "K5WH"
    # sync words as MMDVM correlates them
    assert int("".join(map(str, D.FRAME_SYNC_BITS)), 2) == 0x557650
    assert int("".join(map(str, D.DATA_SYNC_BITS)), 2) == 0xAAB468


class _FakeAmbeDev:
    profile = "DSTR"

    def __init__(self):
        self.n, self.decoded = 0, []

    def set_profile(self, p):
        self.profile = p

    def encode(self, pcm):
        self.n += 1
        return bytes([(self.n * 7 + i) & 0xFF for i in range(8)]) + bytes([self.n >> 8])

    def decode(self, ambe):
        import numpy as np
        self.decoded.append(bytes(ambe))
        return np.zeros(160, np.float32)


class _FakeAmbe:
    def __init__(self):
        self.dev, self.where = _FakeAmbeDev(), "fake"

    def locate(self):
        return self.dev


def _dstar_air(cfg, n):
    import numpy as np
    from flexdv.modes.dstar import DstarEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeAmbe()
    tx = DstarEngine(ctx)
    tx.start_tx()
    parts = []
    for _ in range(n):
        tx.encode_voice(np.zeros(160, np.float32))
        parts.append(tx.modulator.read(len(tx.modulator), pad=False))
    tx.end_tx()
    parts.append(tx.modulator.read(len(tx.modulator), pad=False))
    return np.concatenate(parts)


def _dstar_rx(cfg, bb, skip=0, noise=0.05, seed=1):
    import numpy as np
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes.dstar import DstarEngine
    rng = np.random.default_rng(seed)
    x = np.interp(np.arange(len(bb)) - 0.4, np.arange(len(bb)), bb)       # sub-sample timing offset
    fm = FmSubcarrier(fc=5150.0, hz_per_unit=1200.0, amp=0.5)            # +150 Hz frequency error
    y = np.concatenate([np.zeros(2000, np.float32), np.real(fm.modulate_iq(x)).astype(np.float32),
                        np.zeros(4000, np.float32)])
    y = (y + noise * rng.standard_normal(len(y))).astype(np.float32)[skip:]
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeAmbe()
    rx = DstarEngine(ctx)
    for i in range(0, len(y), 128):
        rx.demodulate(rx.shape_rx(y[i:i + 128]))
    rx.flush_decoder()
    return rx, ctx.ambe.dev.decoded


def test_dstar_rf_loopback(cfg):
    cfg.update({"dstar": {"rf": {"my_suffix": "FLEX", "message": "Hello from FlexDV"}}})
    bb = _dstar_air(cfg, 120)
    rx, got = _dstar_rx(cfg, bb)
    sent = [bytes([(i * 7 + j) & 0xFF for j in range(8)]) + bytes([i >> 8]) for i in range(1, 121)]
    assert got == sent                                       # every AMBE frame, in order, bit-exact
    assert rx.diag["headers_ok"] == 1
    assert rx.status.last_heard == "K5WH/FLEX" and rx.status.last_heard_dest == "CQCQCQ"
    assert rx.status.detail == "Hello from FlexDV"         # slow-data text
    assert rx.status.state == "idle"                       # end of transmission seen


def test_dstar_late_entry_gets_call_from_slow_data(cfg):
    bb = _dstar_air(cfg, 200)
    rx, got = _dstar_rx(cfg, bb, skip=30000)               # join 1.25 s in, header missed
    assert rx.diag["headers_ok"] == 0 and rx.diag["late_entry"] == 1
    assert len(got) > 100
    assert rx.status.last_heard == "K5WH"


def test_dstar_noise_gives_no_frames(cfg):
    import numpy as np
    from flexdv.modes.dstar import DstarEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeAmbe()
    rx = DstarEngine(ctx)
    y = (0.3 * np.random.default_rng(3).standard_normal(24000 * 20)).astype(np.float32)
    for i in range(0, len(y), 128):
        rx.demodulate(rx.shape_rx(y[i:i + 128]))
    assert rx.diag["frames_rx"] == 0 and rx.diag["headers_ok"] == 0


def test_dstar_repeater_header_fields(cfg):
    from flexdv.modes.dstar import DstarEngine
    cfg.update({"dstar": {"rf": {"rpt1": "W5HN   B", "rpt2": "W5HN   G", "urcall": "CQCQCQ"}}})
    h = DstarEngine(WaveformContext(cfg)).tx_header()
    assert h.flags[0] == 0x40 and h.rpt1 == "W5HN   B" and h.rpt2 == "W5HN   G"
    cfg.update({"dstar": {"rf": {"rpt1": "", "rpt2": ""}}})
    h = DstarEngine(WaveformContext(cfg)).tx_header()
    assert h.flags[0] == 0 and h.rpt1 == "DIRECT" and h.rpt2 == "DIRECT"


def test_waveform_dstar_mode_select_sets_up_slice(cfg):
    from flexdv.modes.dstar import DstarEngine

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeAmbe()
        eng = DstarEngine(ctx)
        wf = Waveform(ctx, [eng], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=DTR tx=1 client_handle=0x1A2B3C4D RF_frequency=145.670000 "
                     "agc_mode=med agc_threshold=65 in_use=1")
        await asyncio.sleep(0.3)
        radio.status("slice 0 mode=USB in_use=1")
        await asyncio.sleep(0.3)
        await wf.stop()
        return radio
    radio = asyncio.run(go())
    assert any(" mode=DTR " in c and "underlying_mode=DIGU" in c for c in radio.commands)
    assert "filt 0 200 10000" in radio.commands
    assert "slice set 0 xit_on=1 xit_freq=-5000" in radio.commands
    assert "slice set 0 rit_on=1 rit_freq=-5000" in radio.commands
    assert "slice set 0 agc_mode=slow agc_threshold=0" in radio.commands
    assert "slice set 0 agc_mode=med agc_threshold=65" in radio.commands     # restored on leaving


# ---------------- AMBE relay (stick in the radio, FlexDV on a Pi) ----------------
class _UsbLikeUdp(dv3000.UdpTransport):
    kind = "usb"          # pretend the fake DV3000 is on this host's USB


def _relay_app(cfg, stick_port):
    from flexdv.main import App
    cfg.update({"radio": {"role": "ambe_relay"}})
    app = App(cfg)
    app.role = "ambe_relay"
    dev = dv3000.DV3000(_UsbLikeUdp("127.0.0.1", stick_port))
    assert dev.open()
    app.ctx.ambe.dev, app.ctx.ambe.where = dev, "fake USB"
    return app


def test_ambe_relay_tunnel_over_web_port(cfg):
    from flexdv.web.server import WebServer
    stick = FakeAmbeServer()
    stick.start()
    app = _relay_app(cfg, stick.port)
    result = {}

    async def go():
        ws = WebServer(app, host="127.0.0.1", port=0)
        await ws.start()
        port = ws._srv.sockets[0].getsockname()[1]
        loop = asyncio.get_running_loop()

        def client():
            # what FlexDV on the Pi does with ambe.server_host = radio IP
            dev = dv3000.connect_network("127.0.0.1", 9, transport="tunnel", tunnel_port=port)
            result["product"] = dev.product if dev else None
            if dev:
                dev.set_profile("DSTR")
                result["enc"] = dev.encode(np.zeros(160))
                result["dec"] = dev.decode(bytes(9))
                result["where"] = str(dev.t)
                dev.close()
        await loop.run_in_executor(None, client)
        ws._srv.close()
    asyncio.run(go())
    assert result["product"] == "AMBE3000R"
    assert result["enc"] == bytes(range(9)) and len(result["dec"]) == 160
    assert "relay" in result["where"]
    assert app.ctx.ambe.relayed >= 5 and any("tunnel" in c for c in app.ctx.ambe.clients)


def test_ambe_relay_udp_ambeserver_protocol(cfg):
    stick = FakeAmbeServer()
    stick.start()
    app = _relay_app(cfg, stick.port)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    app.ctx.ambe.start_udp_relay(port)
    import time as _t
    _t.sleep(0.2)
    dev = dv3000.connect_network("127.0.0.1", port, transport="udp")
    assert dev and dev.product == "AMBE3000R"
    assert dev.encode(np.zeros(160)) == bytes(range(9))


def test_relay_refuses_when_not_a_relay(cfg):
    from flexdv.web.server import WebServer
    from flexdv.main import App
    app = App(cfg)                         # role "waveform", share_usb off
    out = {}

    async def go():
        ws = WebServer(app, host="127.0.0.1", port=0)
        await ws.start()
        port = ws._srv.sockets[0].getsockname()[1]
        try:
            await asyncio.get_running_loop().run_in_executor(
                None, lambda: dv3000.TunnelTransport("127.0.0.1", port))
        except OSError as e:
            out["err"] = str(e)
        ws._srv.close()
    asyncio.run(go())
    assert "403" in out["err"]


def test_role_auto_is_relay_inside_radio(cfg, monkeypatch):
    from flexdv.main import App
    app = App(cfg)
    monkeypatch.setenv("FLEXDV_IN_RADIO", "1")
    assert asyncio.run(app._decide_role()) == "ambe_relay"
    monkeypatch.delenv("FLEXDV_IN_RADIO")
    monkeypatch.setenv("SSDR_RADIO_ADDRESS", "172.30.2.1")          # what the radio gives its containers
    assert asyncio.run(app._decide_role()) == "ambe_relay"
    monkeypatch.delenv("SSDR_RADIO_ADDRESS")
    cfg.update({"radio": {"address": "192.168.3.82"}})              # the Pi
    assert asyncio.run(app._decide_role()) == "waveform"
    cfg.update({"radio": {"role": "waveform"}})
    monkeypatch.setenv("FLEXDV_IN_RADIO", "1")
    assert asyncio.run(app._decide_role()) == "waveform"


def test_web_page_javascript_parses():
    """v0.4.0 shipped a duplicate 'const' that blanked the whole page."""
    import re
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    page = open(os.path.join(os.path.dirname(__file__), "..", "flexdv", "web", "index.html")).read()
    js = "\n".join(re.findall(r"<script>(.*?)</script>", page, re.S))
    r = subprocess.run([node, "--check", "-"], input=js, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_dstar_tx_polarity_follows_last_station_heard(cfg):
    cfg.update({"dstar": {"rf": {"tx_polarity": "inverted"}}})
    bb = _dstar_air(cfg, 60)                                # an "other-convention" radio
    cfg.update({"dstar": {"rf": {"tx_polarity": "auto"}}})
    rx, got = _dstar_rx(cfg, bb)
    assert rx.diag["headers_ok"] == 1 and len(got) == 60   # still decoded
    assert rx.diag["rx_polarity"] == "inverted"
    assert rx.tx_inverted() is True                         # and we answer in its polarity
    cfg.update({"dstar": {"rf": {"tx_polarity": "normal"}}})
    assert rx.tx_inverted() is False


def test_dstar_end_detected_on_a_sync_frame(cfg):
    """The D75 ended where a sync frame was due (frame 21k): v0.4.2 missed it ('over lost')."""
    for n in (42, 43, 50):
        bb = _dstar_air(cfg, n)
        rx, got = _dstar_rx(cfg, bb)
        assert len(got) == n and rx.diag["syncs_lost"] == 0 and rx.status.state == "idle", n


def test_dstar_slow_vocoder_drops_late_frames_instead_of_stretching(cfg):
    """A stick slower than real time must not stretch the audio (heard as slow motion)."""
    import time as _t
    from flexdv.modes.dstar import DstarEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeAmbe()
    dev = ctx.ambe.dev
    real = dev.decode

    def slow(ambe):
        _t.sleep(0.03)                      # 30 ms per 20 ms frame
        return real(ambe)
    dev.decode = slow
    rx = DstarEngine(ctx)
    for k in range(100):                    # 2 s of frames arriving in real time
        rx._queue_decode(bytes(9))
        _t.sleep(0.02)
    rx.flush_decoder(3)
    played = len(dev.decoded)
    assert rx.diag.get("late_drops", 0) > 0 and played < 90
    assert played > 50                      # but most still played


class _LateStick:
    """DV3000 stand-in whose replies can be delayed past the driver's timeout."""
    kind = "usb"

    def __init__(self):
        self.inbox = []           # replies "on the wire", with the time they become readable
        self.delay_next = 0.0

    def _reply(self, data):
        t = data[3]
        if t == dv3000.TYPE_CTRL:
            f = data[4]
            return dv3000.packet(0, bytes([dv3000.F_READY if f == dv3000.F_RESET else f]) + b"\x00")
        if t == dv3000.TYPE_SPEECH:
            return dv3000.channel_packet(72, bytes(range(9)))
        return dv3000.packet(dv3000.TYPE_SPEECH, bytes([0, 160]) + b"\x10\x00" * 160)

    def write(self, data):
        import time as _t
        self.inbox.append((_t.monotonic() + self.delay_next, self._reply(data)))
        self.delay_next = 0.0

    def flush_input(self):
        import time as _t
        now = _t.monotonic()
        self.inbox = [(t, r) for t, r in self.inbox if t > now]   # only what has arrived is flushed

    def read_packet(self, timeout):
        import time as _t
        end = _t.monotonic() + timeout
        while True:
            now = _t.monotonic()
            for i, (t, r) in enumerate(self.inbox):
                if t <= now:
                    del self.inbox[i]
                    return r
            if now >= end:
                return None
            _t.sleep(0.002)

    def close(self):
        pass


def test_dv3000_recovers_from_a_late_reply():
    """v0.4.5: one late reply put every later exchange off by one: voice stopped both ways."""
    import time as _t
    stick = _LateStick()
    dev = dv3000.DV3000(stick)
    assert dev.open()
    dev.set_profile("DSTR")
    stick.delay_next = 0.15                       # this reply comes after the 0.1 s timeout
    assert dev.decode(bytes(9)) is None
    _t.sleep(0.1)                                 # ...and is sitting in the buffer now
    for _ in range(20):                           # every exchange after it must still line up
        assert dev.encode(np.zeros(160)) == bytes(range(9))
        pcm = dev.decode(bytes(9))
        assert pcm is not None and len(pcm) == 160


def _gmsk_air(bits):
    import numpy as np
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes.gmsk import GmskModulator
    m = GmskModulator()
    bb = np.concatenate([m(bits), m.flush()])
    fm = FmSubcarrier(fc=5100.0, hz_per_unit=1200.0, amp=0.5)
    y = np.real(fm.modulate_iq(bb)).astype(np.float32)
    rng = np.random.default_rng(4)
    y = np.concatenate([np.zeros(3000, np.float32), y, np.zeros(60000, np.float32)])
    return (y + 0.05 * rng.standard_normal(len(y))).astype(np.float32)


def test_dstar_lone_data_sync_does_not_hang_the_receiver():
    """K5WH v0.4.7 stack dump: an unconfirmed late-entry sync was found again
    and again forever; the mode worker froze and everything stopped."""
    import threading
    import numpy as np
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes import dstarlib as D
    from flexdv.modes.gmsk import DStarReceiver
    bits = np.concatenate([D.preamble_bits(8)] +
                          [D.voice_frame(bytes(9), D.NULL_SLOW, i) for i in range(10)])   # one sync, no more
    y = _gmsk_air(bits)
    done = threading.Event()

    def run():
        fm, rx = FmSubcarrier(fc=5000.0, hz_per_unit=1200.0, amp=0.5), DStarReceiver()
        for i in range(0, len(y), 128):
            rx.process(fm.demodulate(y[i:i + 128]))
        done.set()
    threading.Thread(target=run, daemon=True).start()
    assert done.wait(20), "receiver hung"


def test_dstar_end_pattern_off_the_frame_grid():
    """The D75's overs all ended as 'lost': accept the end pattern anywhere in a frame."""
    import numpy as np
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes import dstarlib as D
    from flexdv.modes.gmsk import DStarReceiver
    h = D.Header(my1="K5WH", my2="D75")
    frames = [D.voice_frame(bytes([i]) * 9, D.NULL_SLOW, i) for i in range(30)]
    for cut in (0, 40, 72):       # end starts 0 / 40 / 72 bits into what would be frame 30
        tail = np.concatenate([D.bits_lsb(bytes(9))[:cut], D.end_bits()]) if cut else D.end_bits()
        bits = np.concatenate([D.preamble_bits(16), D.frame_sync_bits(), D.encode_header(h)] + frames + [tail])
        y = _gmsk_air(bits)
        fm, rx = FmSubcarrier(fc=5000.0, hz_per_unit=1200.0, amp=0.5), DStarReceiver()
        ev = []
        for i in range(0, len(y), 128):
            ev += rx.process(fm.demodulate(y[i:i + 128]))
        kinds = [e.kind for e in ev]
        assert kinds.count("voice") == 30 and "end" in kinds and "lost" not in kinds, (cut, kinds[-3:])


# ---------------- System Fusion ----------------
# MMDVM_CM YSF2DMR code compiled (YSFFICH, YSFPayload, putAMBE2YSF) for these inputs
YSF_REF_FICH = "102d428105feb2f0847284201049510443fe5592cb1f8442db"     # FI=1 CS=2 FN=3 FT=6 DT=2 DG-ID 5
YSF_REF_HEADER = ("f72357c01ba07f3e88df2363c017607f1c88b3185abdc69d1c14b5b9a85aba46921014bef5aa0b7fb4d1178e"
                  "c675a8f77fb81110f2c62bef0e702511499ab83def0e84251e4994641344f633bbd5ba01b41373f60dfbd5890193")
YSF_REF_DCH = "fd2b636ebb", "b9d4fa0655", "12851574f7", "070117e024", "e0c0f1d950"     # 'K5WH      '
YSF_REF_VCH = "2eef07421c5ca21a48d0baa5eb"                                         # a=ABC b=123 c=1555AAA


def test_ysf_framing_matches_mmdvm():
    import numpy as np
    from flexdv.modes import ysflib as Y
    assert Y.fich_encode(Y.Fich(fi=1, cs=2, fn=3, ft=6, dt=2, dgid=5)).hex() == YSF_REF_FICH
    assert Y.header_payload("ALL", "K5WH").hex() == YSF_REF_HEADER
    p = Y.vd2_payload(Y.callsign("K5WH"), [bytes(7)] * 5)
    assert tuple(p[18 * i:18 * i + 5].hex() for i in range(5)) == YSF_REF_DCH
    u = np.array([int(c) for c in format(0xABC, "012b") + format(0x123, "012b") + format(0x1555AAA, "025b")],
                 dtype=np.uint8)
    assert Y.bytes_msb(Y._vch_encode(u)).hex() == YSF_REF_VCH
    # and back again, with channel errors
    soft = Y.bits_msb(bytes.fromhex(YSF_REF_FICH)).astype(np.float32) * 2 - 1
    soft[::17] *= -1
    f, _ = Y.fich_decode(soft)
    assert f is not None and (f.fi, f.fn, f.ft, f.dt, f.dgid) == (1, 3, 6, 2, 5)
    calls, _ = Y.header_decode(Y.bits_msb(bytes.fromhex(YSF_REF_HEADER)).astype(np.float32) * 2 - 1)
    assert calls == ("ALL", "K5WH")


class _FakeYsfDev:
    profile = "YSF"

    def __init__(self):
        self.n, self.decoded = 0, []

    def set_profile(self, p):
        self.profile = p

    @staticmethod
    def frame(n):
        return bytes([(n * 7 + i) & 0xFF for i in range(5)]) + bytes([n & 0xFF, 0x80 if n & 1 else 0])

    def encode(self, pcm):
        self.n += 1
        return self.frame(self.n)

    def decode(self, a):
        import numpy as np
        self.decoded.append(bytes(a))
        return np.zeros(160, np.float32)


class _FakeYsfAmbe:
    def __init__(self):
        self.dev, self.where = _FakeYsfDev(), "fake"

    def locate(self):
        return self.dev

    def reset(self):
        pass


def _ysf_air(cfg, n):
    import numpy as np
    from flexdv.modes.ysf import YsfEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeYsfAmbe()
    tx = YsfEngine(ctx)
    tx.start_tx()
    parts = []
    for _ in range(n):
        tx.encode_voice(np.zeros(160, np.float32))
        parts.append(tx.modulator.read(len(tx.modulator), pad=False))
    tx.end_tx()
    parts.append(tx.modulator.read(len(tx.modulator), pad=False))
    return np.concatenate(parts)


def _ysf_rx(cfg, bb, skip=0, invert=False, noise=0.05):
    import numpy as np
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes.ysf import YsfEngine
    x = np.interp(np.arange(len(bb)) - 0.3, np.arange(len(bb)), bb) * (-1 if invert else 1)
    fm = FmSubcarrier(fc=5150.0, hz_per_unit=1800.0, amp=0.5)
    y = np.concatenate([np.zeros(3000, np.float32), np.real(fm.modulate_iq(x)).astype(np.float32),
                        np.zeros(6000, np.float32)])
    y = (y + noise * np.random.default_rng(2).standard_normal(len(y))).astype(np.float32)[skip:]
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeYsfAmbe()
    rx = YsfEngine(ctx)
    for i in range(0, len(y), 128):
        rx.demodulate(rx.shape_rx(y[i:i + 128]))
    rx.flush_decoder()
    return rx, ctx.ambe.dev.decoded


def test_ysf_rf_loopback(cfg):
    bb = _ysf_air(cfg, 100)
    rx, got = _ysf_rx(cfg, bb)
    assert got == [_FakeYsfDev.frame(i) for i in range(1, 101)]      # every AMBE frame, in order
    assert rx.diag["headers_ok"] == 1 and rx.status.last_heard == "K5WH"
    assert rx.status.state == "idle"                                  # terminator seen


def test_ysf_inverted_and_late_entry(cfg):
    bb = _ysf_air(cfg, 150)
    rx, got = _ysf_rx(cfg, bb, invert=True)
    assert len(got) == 150 and rx.diag["rx_polarity"] == "inverted" and rx.tx_inverted()
    rx, got = _ysf_rx(cfg, bb, skip=40000)
    assert rx.diag["late_entry"] == 1 and len(got) > 60 and rx.status.last_heard == "K5WH"


def test_ysf_noise_gives_no_frames(cfg):
    import numpy as np
    from flexdv.modes.ysf import YsfEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeYsfAmbe()
    rx = YsfEngine(ctx)
    y = (0.3 * np.random.default_rng(6).standard_normal(24000 * 20)).astype(np.float32)
    for i in range(0, len(y), 128):
        rx.demodulate(rx.shape_rx(y[i:i + 128]))
    assert rx.diag["fich_ok"] == 0 and rx.diag["voice_frames"] == 0


def test_waveform_ysf_mode_select_sets_up_slice(cfg):
    from flexdv.modes.ysf import YsfEngine

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeYsfAmbe()
        wf = Waveform(ctx, [YsfEngine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=YSF tx=1 client_handle=0x1A2B3C4D RF_frequency=145.570000 "
                     "agc_mode=med agc_threshold=65 in_use=1")
        await asyncio.sleep(0.3)
        await wf.stop()
        return radio
    radio = asyncio.run(go())
    assert any("mode=YSF" in c and "underlying_mode=DIGU" in c for c in radio.commands)
    assert "slice set 0 xit_on=1 xit_freq=-5000" in radio.commands
    assert "slice set 0 rit_on=1 rit_freq=-5000" in radio.commands
    assert "slice set 0 agc_mode=slow agc_threshold=0" in radio.commands


class _RateStick(_LateStick):
    """Answers like a DV3000 whose rate index 33 is 72-bit (with FEC) and 34 is 49-bit."""

    def __init__(self):
        super().__init__()
        self.bits = 72

    def _reply(self, data):
        if data[3] == dv3000.TYPE_CTRL and data[4] == dv3000.F_RATET:
            self.bits = {33: 72, 34: 49}.get(data[5], 0)
        if data[3] == dv3000.TYPE_SPEECH:
            return dv3000.channel_packet(self.bits, bytes((self.bits + 7) // 8))
        return super()._reply(data)


def test_ysf_rate_is_checked_on_the_stick():
    """v0.5.0 assumed index 33 = 49 bits; no Fusion audio either way on the ThumbDV."""
    stick = _RateStick()
    dev = dv3000.DV3000(stick)
    assert dev.open()
    dev.set_profile("YSF")
    assert dev.profile == "YSF" and "34" in dev.rate_note
    assert len(dev.encode(np.zeros(160))) == 7                  # 49 bits -> 7 bytes


def test_ysf_dvsi_bit_order_is_droidstars():
    """v0.5.1 fed the stick's 49 bits straight into Fusion order: garbled both ways."""
    import numpy as np
    from flexdv.modes import ysflib as Y
    for dvsi_bit, fusion_bit in ((0, 0), (3, 1), (1, 18), (2, 36), (48, 35), (38, 48)):
        d = np.zeros(56, dtype=np.uint8)
        d[dvsi_bit] = 1
        u = Y.ambe49_to_bits(Y.bytes_msb(d))
        assert list(np.flatnonzero(u)) == [fusion_bit], (dvsi_bit, np.flatnonzero(u))
        assert Y.bits_to_ambe49(u) == Y.bytes_msb(d)


def test_mic_gain_and_limiter_before_the_vocoder(cfg):
    import numpy as np
    from flexdv.modes.ysf import YsfEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeYsfAmbe()
    eng = YsfEngine(ctx)
    eng.start_tx()
    hot = np.full(160, 0.99, dtype=np.float32)               # a mic at full scale
    out = eng._mic_level(hot)
    assert abs(out[0] - 0.99 * 10 ** (-25 / 20)) < 1e-3      # Fusion default -25 dB
    cfg.update({"ysf": {"mic_gain_db": 12}})
    out = eng._mic_level(hot)
    assert out.max() < 1.0                                   # soft limit, never hard clip
    cfg.update({"ysf": {"mic_gain_db": "junk"}})
    assert eng._mic_level(hot).max() < 1.0                   # bad setting falls back
    eng.end_tx()


def test_ysf_tx_polarity_survives_idle_time_and_restart(cfg):
    """v0.5.3: after 10 s without Fusion the TX polarity fell back to normal; the
    Yaesu (AMS) then dropped to analog FM and nothing worked either way."""
    from flexdv.modes.ysf import YsfEngine
    bb = _ysf_air(cfg, 60)
    rx, _ = _ysf_rx(cfg, bb, invert=True)                 # an inverted Yaesu is heard
    assert rx.tx_inverted()
    rx._pol, rx._pol_time = None, 0.0                    # receiver lock dropped after silence
    assert rx.tx_inverted()
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeYsfAmbe()
    assert YsfEngine(ctx).tx_inverted()                  # and after a restart


def test_saving_settings_keeps_the_ambe_stick(cfg):
    """v0.5.3: every Save (e.g. the mic level) closed the stick; voice stopped until restart."""
    from flexdv.main import App
    app = App(cfg)
    stick = FakeAmbeServer()
    stick.start()
    dev = dv3000.connect_network("127.0.0.1", stick.port)
    app.ctx.ambe.dev = dev

    async def go():
        assert app.config.update({"ysf": {"mic_gain_db": -22}}) == []
        await app.config_saved()
    asyncio.run(go())
    assert app.ctx.ambe.dev is dev                       # untouched by an unrelated save


def test_ambe_mode_finds_the_stick_again_after_a_reset(cfg):
    import time as _t
    from flexdv.modes.ysf import YsfEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeYsfAmbe()
    eng = YsfEngine(ctx)
    eng._running = True
    dev = ctx.ambe.dev
    ctx.ambe.dev = None                                   # closed behind the engine's back
    ctx.ambe.locate = lambda: setattr(ctx.ambe, "dev", dev) or dev
    assert eng._dev() is None                             # this frame is lost...
    for _ in range(50):
        if ctx.ambe.dev is dev:
            break
        _t.sleep(0.02)
    assert eng._dev() is dev                              # ...but the stick is back


# ---------------- NXDN ----------------
# MMDVMHost NXDNLICH/NXDNSACCH/NXDNFACCH1/NXDNAudio compiled, frames before scrambling
NXDN_REF_HEADER = "00000d5576b4a1424000202b402647211040042031098064743308422343402647211040042031098064743308422343"   # LICH RDCH/NS/FACCH, SACCH RAN 1 idle, 2x FACCH1
NXDN_REF_VOICE = "00000ddf5c720377200bec4b0320390e37c13fbda963516733344f9304fd0320390e37c13fbda963516733344f9304fd"    # LICH RDCH/SS/none, SACCH RAN 1 struct 3, 4 VCH
NXDN_REF_AMBE = "052a4f7499be80082d52779cc1e6"     # the two 49-bit frames used (bits 0-48, 49-97)


def test_nxdn_framing_matches_mmdvmhost():
    import numpy as np
    from flexdv.modes import nxdnlib as N
    l3 = bytes((0x01, 0x00, 0x00, 0x04, 0xD2, 0xFD, 0xE8, 0, 0, 0))
    bits = np.zeros(384, np.uint8)
    N.lich_encode(bits, N.lich_byte(2, 0, 0))
    N.sacch_encode(bits, 1, 0, N.SACCH_IDLE)
    N.facch1_encode(bits, 96, l3)
    N.facch1_encode(bits, 240, l3)
    assert N.bytes_msb(bits).hex() == NXDN_REF_HEADER
    bits = np.zeros(384, np.uint8)
    N.lich_encode(bits, N.lich_byte(2, 2, 3))
    N.sacch_encode(bits, 1, 3, bytes((0x12, 0x34, 0x40)))
    ab = N.bits_msb(bytes.fromhex(NXDN_REF_AMBE))
    for k, u in enumerate((ab[0:49], ab[49:98], ab[0:49], ab[49:98])):
        bits[96 + 72 * k:96 + 72 * (k + 1)] = N.vch_encode(u)
    assert N.bytes_msb(bits).hex() == NXDN_REF_VOICE
    # decoders, with a couple of channel errors in each part
    soft = N.bits_msb(bytes.fromhex(NXDN_REF_HEADER)).astype(np.float32) * 2 - 1
    soft[[40, 110, 260]] *= -1
    assert N.lich_decode(soft) is not None
    assert N.sacch_decode(soft)[0] == (0, 1, bytes((0x10, 0, 0)))
    assert N.facch1_decode(soft, 96)[0] == l3
    soft = N.bits_msb(bytes.fromhex(NXDN_REF_VOICE)).astype(np.float32) * 2 - 1
    soft[[100, 130]] *= -1                               # Golay corrects these
    u, fixes = N.vch_decode(soft[96:168])
    assert np.array_equal(u, ab[0:49]) and fixes == 2


def _nxdn_air(cfg, n):
    import numpy as np
    from flexdv.modes.nxdn import NxdnEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeYsfAmbe()
    tx = NxdnEngine(ctx)
    tx.start_tx()
    parts = []
    for _ in range(n):
        tx.encode_voice(np.zeros(160, np.float32))
        parts.append(tx.modulator.read(len(tx.modulator), pad=False))
    tx.end_tx()
    parts.append(tx.modulator.read(len(tx.modulator), pad=False))
    return np.concatenate(parts)


def _nxdn_rx(cfg, bb, skip=0, invert=False, noise=0.04):
    import numpy as np
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes.nxdn import NxdnEngine
    x = np.interp(np.arange(len(bb)) - 0.3, np.arange(len(bb)), bb) * (-1 if invert else 1)
    fm = FmSubcarrier(fc=5150.0, hz_per_unit=700.0, amp=0.5)
    y = np.concatenate([np.zeros(3000, np.float32), np.real(fm.modulate_iq(x)).astype(np.float32),
                        np.zeros(8000, np.float32)])
    y = (y + noise * np.random.default_rng(2).standard_normal(len(y))).astype(np.float32)[skip:]
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeYsfAmbe()
    rx = NxdnEngine(ctx)
    for i in range(0, len(y), 128):
        rx.demodulate(rx.shape_rx(y[i:i + 128]))
    rx.flush_decoder()
    return rx, ctx.ambe.dev.decoded


def test_nxdn_rf_loopback(cfg):
    cfg.update({"nxdn": {"rf": {"nxdn_id": 1234, "talkgroup": 65000, "ran": 1}}})
    bb = _nxdn_air(cfg, 100)
    rx, got = _nxdn_rx(cfg, bb)
    assert got == [_FakeYsfDev.frame(i) for i in range(1, 101)]
    assert rx.diag["headers_ok"] == 1 and rx.diag["last_ran"] == 1
    assert rx.status.last_heard == "1234" and rx.status.last_heard_dest == "TG 65000"
    assert rx.status.state == "idle"                                   # TX_REL seen


def test_nxdn_inverted_and_late_entry(cfg):
    cfg.update({"nxdn": {"rf": {"nxdn_id": 4321}}})
    bb = _nxdn_air(cfg, 160)
    rx, got = _nxdn_rx(cfg, bb, invert=True)
    assert len(got) == 160 and rx.diag["rx_polarity"] == "inverted" and rx.tx_inverted()
    rx, got = _nxdn_rx(cfg, bb, skip=50000)
    assert rx.diag["late_entry"] == 1 and len(got) > 40 and rx.status.last_heard == "4321"


def test_nxdn_noise_gives_no_frames(cfg):
    import numpy as np
    from flexdv.modes.nxdn import NxdnEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeYsfAmbe()
    rx = NxdnEngine(ctx)
    y = (0.3 * np.random.default_rng(9).standard_normal(24000 * 30)).astype(np.float32)
    for i in range(0, len(y), 128):
        rx.demodulate(rx.shape_rx(y[i:i + 128]))
    assert rx.diag["voice_frames"] == 0 and rx.diag["headers_ok"] == 0


def test_waveform_nxdn_mode_select_sets_up_slice(cfg):
    from flexdv.modes.nxdn import NxdnEngine

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeYsfAmbe()
        wf = Waveform(ctx, [NxdnEngine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=NXDN tx=1 client_handle=0x1A2B3C4D RF_frequency=145.590000 "
                     "agc_mode=med agc_threshold=65 in_use=1")
        await asyncio.sleep(0.3)
        await wf.stop()
        return radio
    radio = asyncio.run(go())
    assert any("mode=NXDN" in c and "underlying_mode=DIGU" in c for c in radio.commands)
    assert "slice set 0 xit_on=1 xit_freq=-5000" in radio.commands
    assert "slice set 0 agc_mode=slow agc_threshold=0" in radio.commands


def test_nxdn_answers_on_the_ran_and_group_it_heard(cfg):
    """K5WH's AT-890 decoded nothing from the Flex: answer with the RAN, talkgroup and
    call options of the station heard, not the RAN 1 / TG 65000 defaults."""
    import numpy as np
    from flexdv.modes import nxdnlib as N
    cfg.update({"nxdn": {"rf": {"nxdn_id": 3106, "ran": 1, "talkgroup": 65000}}})
    other = {"nxdn": {"rf": {"nxdn_id": 2001, "ran": 7, "talkgroup": 100, "follow_heard": False}}}
    import copy
    from flexdv.config import Config
    import tempfile, pathlib
    cfg2 = Config(pathlib.Path(tempfile.mkdtemp()) / "c.json")
    cfg2.update(copy.deepcopy(other))
    bb = _nxdn_air(cfg2, 40)                                  # the AT-890: RAN 7, TG 100
    rx, _ = _nxdn_rx(cfg, bb)                                 # FlexDV hears it...
    assert rx.diag["last_ran"] == 7
    assert cfg.get("nxdn", "rf", "learned_ran") == 7 and cfg.get("nxdn", "rf", "learned_tg") == 100
    reply = _nxdn_air(cfg, 40)                                # ...and answers
    back, _ = _nxdn_rx(cfg2, reply)
    assert back.diag["last_ran"] == 7 and back.status.last_heard == "3106"
    assert back.status.last_heard_dest == "TG 100"
    cfg.update({"nxdn": {"rf": {"follow_heard": False}}})     # and the manual values when told to
    reply = _nxdn_air(cfg, 40)
    back, _ = _nxdn_rx(cfg2, reply)
    assert back.diag["last_ran"] == 1 and back.status.last_heard_dest == "TG 65000"


# ---------------- NXDN: no transmit as ID 0, talkgroup learned on late entry ----------------
def test_nxdn_refuses_to_transmit_as_id_0(cfg):
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeYsfAmbe()
    from flexdv.modes.nxdn import NxdnEngine
    tx = NxdnEngine(ctx)
    tx.start_tx()
    import numpy as np
    for _ in range(8):
        tx.encode_voice(np.zeros(160, np.float32))
    tx.end_tx()
    assert len(tx.modulator) == 0 and "NXDN ID" in tx.status.detail


def test_nxdn_late_entry_learns_the_talkgroup(cfg):
    import copy, tempfile, pathlib
    from flexdv.config import Config
    cfg2 = Config(pathlib.Path(tempfile.mkdtemp()) / "c.json")
    cfg2.update({"nxdn": {"rf": {"nxdn_id": 2001, "ran": 7, "talkgroup": 100, "follow_heard": False}}})
    bb = _nxdn_air(cfg2, 160)
    rx, _ = _nxdn_rx(cfg, bb, skip=50000)                     # joined mid-call: no header
    assert rx.diag["late_entry"] == 1
    assert cfg.get("nxdn", "rf", "learned_ran") == 7 and cfg.get("nxdn", "rf", "learned_tg") == 100


# ---------------- DMR simplex RF ----------------
# MMDVMHost (DMRFullLC, DMRSlotType, DMREMB, DMREmbeddedData, Sync) compiled for these:
# CC 1, ID 3106001 -> TG 99, header, terminator, then voice A..F with AMBE bytes
# (burst*37 + i*11 + 5) & 255
DMR_MMDVM_REF = """
022805ee0a603cf05d805060c46d5d7f77fd757e301c0280252036405b816383af
0247053a0ad03c885df050c0c4ad5d7f77fd7579650801b822403a0053817a839c
05101b26313c47525d68737e8997f7d5dd57dfd49faab5c0cbd6e1ecf7020d1823
2a35404b56616c77828d98a3aeb130c050606919c4cfdae5f0fb06111c27323d48
4f5a65707b86919ca7b2bdc8d3d17090f050074ee9f4ff0a15202b36414c57626d
747f8a95a0abb6c1ccd7e2edf801709172b0f7430e19242f3a45505b66717c8792
99a4afbac5d0dbe6f1fc07121d215173a2835078333e49545f6a75808b96a1acb7
bec9d4dfeaf5000b16212c374241100000000e2d58636e79848f9aa5b0bbc6d1dc
""".split()


def test_dmr_bursts_match_mmdvmhost():
    from flexdv.modes import dmrlib as D
    lc = D.LC(src=3106001, dst=99)
    got = [D.data_burst(lc, 1, D.DT_VOICE_LC_HEADER).hex(), D.data_burst(lc, 1, D.DT_TERMINATOR_WITH_LC).hex()]
    frags = D.embedded_lc_encode(lc)
    for n in range(6):
        a = bytes((n * 37 + i * 11 + 5) & 255 for i in range(27))
        got.append(D.voice_burst([a[0:9], a[9:18], a[18:27]], n, 1, frags).hex())
    assert got == DMR_MMDVM_REF


def test_dmr_decoders_correct_errors():
    import random
    import numpy as np
    from flexdv.modes import dmrlib as D
    rng = random.Random(5)
    for _ in range(30):
        cc = rng.randrange(16)
        lc = D.LC(src=rng.randrange(1, 1 << 24), dst=rng.randrange(1, 1 << 24), flco=rng.choice([0, 3]))
        b = D.bits_msb(D.data_burst(lc, cc, 1)).copy()
        for i in rng.sample(range(264), 3):
            b[i] ^= 1
        assert D.slot_type_decode(b)[:2] == (cc, 1) and D.full_lc_decode(b, 1)[0] == lc
        frags = [f.copy() for f in D.embedded_lc_encode(lc)]
        frags[rng.randrange(4)][rng.randrange(32)] ^= 1
        assert D.embedded_lc_decode(frags) == lc
        v = D.bits_msb(D.voice_burst([bytes(9)] * 3, 2, cc, frags)).copy()
        v[D.EMB_POS[rng.randrange(16)]] ^= 1
        assert D.emb_decode(v)[0] == cc and D.emb_decode(v)[2] == 3


class _FakeDmrDev:
    profile = "DMR"

    def __init__(self):
        self.n = 0
        self.decoded = []

    @staticmethod
    def frame(n):
        return bytes([(n * 7 + i * 13) & 0xFF for i in range(8)]) + bytes([n & 0xFF])

    def set_profile(self, p):
        self.profile = p

    def encode(self, pcm):
        self.n += 1
        return self.frame(self.n)

    def decode(self, a):
        import numpy as np
        self.decoded.append(bytes(a))
        return np.zeros(160, np.float32)


class _FakeDmrAmbe:
    def __init__(self):
        self.dev = _FakeDmrDev()
        self.where = "fake"

    def locate(self):
        return self.dev

    def reset(self):
        pass


def _dmr_air(cfg, n):
    import numpy as np
    from flexdv.modes.dmr import DmrEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeDmrAmbe()
    tx = DmrEngine(ctx)
    tx.start_tx()
    parts = []
    for _ in range(n):
        tx.encode_voice(np.zeros(160, np.float32))
        parts.append(tx.modulator.read(len(tx.modulator), pad=False))
    tx.end_tx()
    parts.append(tx.modulator.read(len(tx.modulator), pad=False))
    return np.concatenate(parts)


def _dmr_rx(cfg, bb, skip=0, invert=False, noise=0.04, gate=True):
    import numpy as np
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes.dmr import DmrEngine
    x = np.interp(np.arange(len(bb)) - 0.3, np.arange(len(bb)), bb) * (-1 if invert else 1)
    fm = FmSubcarrier(fc=5150.0, hz_per_unit=1296.0, amp=0.5)
    y = np.real(fm.modulate_iq(x)).astype(np.float32)
    if gate:      # a DMO radio keys only for its own 27.5 ms burst in each 60 ms
        k = int(float(cfg.get("dmr", "rf", "preamble_ms", default=200)) * 1.2) * 20 + 710
        while k < len(y):
            y[k:k + 720] = 0
            k += 1440
    y = np.concatenate([np.zeros(3000, np.float32), y, np.zeros(8000, np.float32)])
    y = (y + noise * np.random.default_rng(2).standard_normal(len(y))).astype(np.float32)[skip:]
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeDmrAmbe()
    rx = DmrEngine(ctx)
    for i in range(0, len(y), 128):
        rx.demodulate(rx.shape_rx(y[i:i + 128]))
    rx.flush_decoder()
    return rx, ctx.ambe.dev.decoded


def test_dmr_rf_loopback(cfg):
    cfg.update({"station": {"dmr_id": 3106001}, "dmr": {"rf": {"talkgroup": 99, "color_code": 1}}})
    bb = _dmr_air(cfg, 120)
    for gate in (False, True):
        rx, got = _dmr_rx(cfg, bb, gate=gate)
        assert got == [_FakeDmrDev.frame(i) for i in range(1, 121)]
        assert rx.diag["headers_ok"] >= 1 and rx.diag["terminators"] >= 1 and rx.diag["emb_lc_ok"] >= 5
        assert rx.status.last_heard == "3106001" and rx.status.last_heard_dest == "TG 99"
        assert rx.status.state == "idle"


def test_dmr_inverted_and_late_entry(cfg):
    cfg.update({"station": {"dmr_id": 3106002}})
    bb = _dmr_air(cfg, 150)
    rx, got = _dmr_rx(cfg, bb, invert=True)
    assert len(got) == 150 and rx.diag["rx_polarity"] == "inverted" and rx.tx_inverted()
    rx, got = _dmr_rx(cfg, bb, skip=3000 + 240 * 20 + 1440 * 12 + 300, invert=True)
    assert rx.diag["late_entry"] == 1 and rx.diag["headers_ok"] == 0 and len(got) > 60
    assert rx.status.last_heard == "3106002"                    # from the embedded LC


def test_dmr_noise_gives_no_bursts(cfg):
    import numpy as np
    from flexdv.modes.dmr import DmrEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeDmrAmbe()
    rx = DmrEngine(ctx)
    y = (0.3 * np.random.default_rng(9).standard_normal(24000 * 30)).astype(np.float32)
    for i in range(0, len(y), 128):
        rx.demodulate(rx.shape_rx(y[i:i + 128]))
    assert rx.diag["voice_bursts"] == 0 and rx.diag["headers_ok"] == 0


def test_dmr_refuses_to_transmit_without_an_id(cfg):
    import numpy as np
    from flexdv.modes.dmr import DmrEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeDmrAmbe()
    tx = DmrEngine(ctx)
    tx.start_tx()
    for _ in range(6):
        tx.encode_voice(np.zeros(160, np.float32))
    tx.end_tx()
    assert len(tx.modulator) == 0 and "DMR ID" in tx.status.detail


def test_dmr_answers_on_the_colour_code_and_group_it_heard(cfg):
    import tempfile, pathlib
    from flexdv.config import Config
    cfg.update({"station": {"dmr_id": 3106001}, "dmr": {"rf": {"talkgroup": 99, "color_code": 1}}})
    cfg2 = Config(pathlib.Path(tempfile.mkdtemp()) / "c.json")
    cfg2.update({"station": {"dmr_id": 3100002}, "dmr": {"rf": {"talkgroup": 3148, "color_code": 7,
                                                                 "follow_heard": False}}})
    rx, _ = _dmr_rx(cfg, _dmr_air(cfg2, 30))                  # the other radio: CC 7, TG 3148
    assert cfg.get("dmr", "rf", "learned_cc") == 7 and cfg.get("dmr", "rf", "learned_tg") == 3148
    back, _ = _dmr_rx(cfg2, _dmr_air(cfg, 30))                # FlexDV answers on CC 7 / TG 3148
    assert back.diag["last_cc"] == 7 and back.status.last_heard == "3106001"
    assert back.status.last_heard_dest == "TG 3148"
    cfg.update({"dmr": {"rf": {"follow_heard": False}}})
    back, _ = _dmr_rx(cfg2, _dmr_air(cfg, 30))
    assert back.diag["last_cc"] == 1 and back.status.last_heard_dest == "TG 99"


def test_waveform_dmr_mode_select_sets_up_slice(cfg):
    from flexdv.modes.dmr import DmrEngine

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeDmrAmbe()
        wf = Waveform(ctx, [DmrEngine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=DMR tx=1 client_handle=0x1A2B3C4D RF_frequency=145.510000 "
                     "agc_mode=med agc_threshold=65 in_use=1")
        await asyncio.sleep(0.3)
        await wf.stop()
        return radio
    radio = asyncio.run(go())
    assert any("mode=DMR" in c and "underlying_mode=DIGU" in c for c in radio.commands)
    assert "slice set 0 xit_on=1 xit_freq=-5000" in radio.commands


# ---------------- DMR networks: server / talkgroup lists, Brandmeister and TGIF login + transmit ----------------
def _fake_lists(tmp_path=None, fail=False):
    from flexdv.net.lists import Lists
    calls = []

    def fetch(url):
        calls.append(url)
        if fail:
            raise OSError("no internet")
        if url.endswith("/master"):
            return [{"id": 3102, "country": "US", "address": "10.0.0.2"}, {"id": 2341, "country": "GB", "address": "10.0.0.3"},
                    {"id": 9999, "country": "XX"}]
        if url.endswith("/talkgroup"):
            return {"91": "World-wide", "3148": "Texas", "x": "junk", "93": "North  America\r\n"}
        return [{"network": "TGIF", "id": "31665", "name": "TGIF  hub "}, {"network": "TGIF", "id": "bad"}]
    lists = Lists(tmp_path / "lists.json" if tmp_path else None, fetch=fetch, autostart=False)
    return lists, calls


def test_lists_builtin_then_live_and_cached(tmp_path):
    from flexdv.net.lists import Lists
    lists, calls = _fake_lists(tmp_path)
    d = lists.dmr("brandmeister")
    assert d["servers_source"] == "built-in" and len(d["servers"]) == 40 and d["talkgroups_source"] == "built-in"
    assert {"id": "3102", "label": "3102 - Dallas, TX", "address": "74.91.114.19", "country": "US",
            "country_name": "United States", "place": "Dallas, TX"} in d["servers"]
    assert lists.refresh("bm_masters") and lists.refresh("bm_tgs") and lists.refresh("tgif_tgs")
    d = lists.dmr("brandmeister")
    assert [s["id"] for s in d["servers"]] == ["2341", "3102"] and d["servers_source"] == "live"
    assert d["talkgroups"] == [{"id": 91, "name": "World-wide"}, {"id": 93, "name": "North America"},
                               {"id": 3148, "name": "Texas"}]
    t = lists.dmr("tgif")
    assert t["talkgroups"] == [{"id": 31665, "name": "TGIF hub"}] and t["servers"][0]["id"] == "tgif.network"
    again = Lists(tmp_path / "lists.json", fetch=lambda u: 1 / 0, autostart=False)   # cache survives a restart
    assert again.dmr("brandmeister")["servers_source"] == "live"
    assert not again.refresh("bm_tgs") and again.dmr("brandmeister")["talkgroups"][0]["name"] == "World-wide"


def test_lists_server_address():
    lists, _ = _fake_lists(fail=True)
    assert lists.server_address("brandmeister", "3102") == "74.91.114.19"
    assert lists.server_address("brandmeister", "3102.master.brandmeister.network") == "74.91.114.19"
    assert lists.server_address("brandmeister", "44.1.2.3") == "44.1.2.3"          # typed in
    assert lists.server_address("tgif", "") == "tgif.network"
    assert lists.server_address("tgif", "prime.tgif.network") == "prime.tgif.network"


def test_config_migrates_old_master_host_name(tmp_path):
    import json
    from flexdv.config import Config
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"dmr": {"network": {"master": "3103.master.brandmeister.network",
                                                 "masters": ["a"], "password": "pw"}}}))
    c = Config(p)
    assert c.get("dmr", "network", "master") == "3103" and "masters" not in c.get("dmr", "network")
    pub = c.public()["dmr"]["network"]
    assert pub["password"] == "" and pub["password_set"] and pub["tgif_password"] == "" and not pub["tgif_password_set"]
    c.update({"dmr": {"network": {"tgif_password": "key1", "password": ""}}})          # blank keeps the old one
    assert c.get("dmr", "network", "password") == "pw" and c.get("dmr", "network", "tgif_password") == "key1"
    assert c.update({"dmr": {"network": {"timeslot": 3}}})


class _FakeMaster(asyncio.DatagramProtocol):
    """Enough of a Brandmeister/TGIF master: salted SHA-256 login, pong, records DMRD."""

    def __init__(self, password):
        self.pw, self.salt = password.encode(), bytes.fromhex("01020304")
        self.packets, self.rptc, self.peer, self.transport = [], b"", None, None

    def connection_made(self, t):
        self.transport = t

    def datagram_received(self, d, addr):
        import hashlib
        self.peer = addr
        if d.startswith(b"RPTL"):
            self.transport.sendto(b"RPTACK" + self.salt, addr)
        elif d.startswith(b"RPTK"):
            ok = d[8:40] == hashlib.sha256(self.salt + self.pw).digest()
            self.transport.sendto(b"RPTACK" + d[4:8] if ok else b"MSTNAK" + d[4:8], addr)
        elif d.startswith(b"RPTC"):
            self.rptc = d
            self.transport.sendto(b"RPTACK" + d[4:8], addr)
        elif d.startswith(b"RPTPING"):
            self.transport.sendto(b"MSTPONG" + d[7:11], addr)
        elif d.startswith(b"DMRD"):
            self.packets.append(d)


def _net_engine(cfg, network, password, master_pw, slot=2):
    """Log a DMR engine in to a fake master over UDP on localhost; returns (engine, master, run)."""
    from flexdv.modes.dmr import DmrEngine
    from flexdv.net.manager import NetworkManager
    lists, _ = _fake_lists(fail=True)
    out = {}

    async def go(body):
        loop = asyncio.get_running_loop()
        tr, master = await loop.create_datagram_endpoint(lambda: _FakeMaster(master_pw), local_addr=("127.0.0.1", 0))
        port = tr.get_extra_info("sockname")[1]
        server = {"network": network, "port": port, "timeslot": slot, "talkgroup": 3148,
                  ("tgif_server" if network == "tgif" else "master"): "127.0.0.1",
                  ("tgif_password" if network == "tgif" else "password"): password}
        cfg.update({"station": {"dmr_id": 3106001, "dmr_ssid": 1}, "dmr": {"operation": "network", "network": server}})
        ctx = WaveformContext(cfg)
        ctx.ambe, ctx.lists = _FakeDmrAmbe(), lists
        ctx.net = NetworkManager(ctx)
        eng = DmrEngine(ctx)
        ctx.net.mode_selected("DMR", eng)
        for _ in range(50):
            await asyncio.sleep(0.02)
            if ctx.net.active and ctx.net.active.state in ("connected", "refused"):
                break
        out["state"] = ctx.net.active.state
        await body(eng, master, ctx)
        await ctx.net.active.stop()
        tr.close()
    return out, go


def test_dmr_network_transmit_brandmeister(cfg):
    import numpy as np
    from flexdv.modes import dmrlib as D
    got = {}

    async def body(eng, master, ctx):
        loop = asyncio.get_running_loop()

        def talk():
            eng.start_tx()
            for _ in range(13):                       # 4 bursts + 1 frame
                eng.encode_voice(np.zeros(160, np.float32))
            eng.end_tx()
        await loop.run_in_executor(None, talk)
        await asyncio.sleep(0.2)
        got["pk"], got["rptc"], got["detail"] = list(master.packets), master.rptc, eng.status.detail
    out, go = _net_engine(cfg, "brandmeister", "secret", "secret")
    asyncio.run(go(body))
    assert out["state"] == "connected"
    rptc = got["rptc"]
    assert rptc[4:8] == (310600101).to_bytes(4, "big") and rptc[8:16].strip() == b"K5WH" and rptc[97:98] == b"4"
    pk = got["pk"]
    assert len(pk) == 2 + 5 + 2 and all(len(p) == 55 for p in pk)
    assert all(p[5:8] == (3106001).to_bytes(3, "big") and p[8:11] == (3148).to_bytes(3, "big") for p in pk)
    assert all(p[11:15] == (310600101).to_bytes(4, "big") for p in pk)
    assert [p[15] for p in pk] == [0xA1, 0xA1, 0x90, 0x81, 0x82, 0x83, 0x84, 0xA2, 0xA2]   # TS2, group
    assert [p[4] for p in pk] == list(range(9)) and len({p[16:20] for p in pk}) == 1
    lc, _ = D.full_lc_decode(D.bits_msb(pk[0][20:53]), D.DT_VOICE_LC_HEADER)
    assert lc == D.LC(src=3106001, dst=3148)
    assert D.voice_ambe(D.bits_msb(pk[2][20:53])) == [_FakeDmrDev.frame(i) for i in (1, 2, 3)]
    assert D.voice_ambe(D.bits_msb(pk[6][20:53]))[:1] == [_FakeDmrDev.frame(13)]
    assert "Brandmeister" in got["detail"]


def test_dmr_network_tgif_login_and_slot1(cfg):
    import numpy as np
    got = {}

    async def body(eng, master, ctx):
        await asyncio.get_running_loop().run_in_executor(None, lambda: (eng.start_tx(), [eng.encode_voice(
            np.zeros(160, np.float32)) for _ in range(3)], eng.end_tx()))
        await asyncio.sleep(0.2)
        got["pk"], got["rptc"], got["desc"] = list(master.packets), master.rptc, ctx.net.describe()
    out, go = _net_engine(cfg, "tgif", "", "passw0rd", slot=1)     # blank key = legacy password
    asyncio.run(go(body))
    assert out["state"] == "connected" and got["rptc"][97:98] == b"3"
    assert got["pk"] and all(p[15] & 0x80 == 0 for p in got["pk"])                  # timeslot 1
    assert got["desc"]["network"] == "TGIF"


def test_dmr_network_wrong_password_and_no_login(cfg):
    import numpy as np
    got = {}

    async def body(eng, master, ctx):
        await asyncio.get_running_loop().run_in_executor(None, lambda: (eng.start_tx(), eng.encode_voice(
            np.zeros(160, np.float32)), eng.end_tx()))
        got["pk"], got["detail"] = list(master.packets), eng.status.detail
    out, go = _net_engine(cfg, "brandmeister", "wrong", "secret")
    asyncio.run(go(body))
    assert out["state"] == "refused" and got["pk"] == [] and "not logged in" in got["detail"]


def test_dmr_network_receive_from_master(cfg):
    from flexdv.modes import dmrlib as D
    from flexdv.net.brandmeister import dmrd
    got = {}

    async def body(eng, master, ctx):
        lc = D.LC(src=2340001, dst=91)
        fr = D.embedded_lc_encode(lc)
        sent = []
        for n in range(6):
            a = [_FakeDmrDev.frame(3 * n + k) for k in (1, 2, 3)]
            sent += a
            master.transport.sendto(dmrd(n, 2340001, 91, 1, 2, True, "sync" if n == 0 else "voice", n, 7,
                                         D.voice_burst(a, n, 1, fr)), master.peer)
        await asyncio.sleep(0.2)
        while eng.background():
            pass
        got["sent"], got["dec"] = sent, list(ctx.ambe.dev.decoded)
        got["heard"] = eng.status.last_heard
    out, go = _net_engine(cfg, "brandmeister", "pw", "pw")
    asyncio.run(go(body))
    assert got["dec"] == got["sent"] and got["heard"] == "2340001"


def test_web_lists_endpoint(cfg):
    from flexdv.web.server import WebServer
    from flexdv.main import App
    import json as _json
    app = App(cfg)
    app.ctx.lists, _ = _fake_lists(fail=True)
    out = {}

    async def go():
        ws = WebServer(app, host="127.0.0.1", port=0)
        await ws.start()
        port = ws._srv.sockets[0].getsockname()[1]
        for net in ("brandmeister", "tgif"):
            r, w = await asyncio.open_connection("127.0.0.1", port)
            w.write(f"GET /api/lists/dmr/{net} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
            await w.drain()
            data = await r.read()
            out[net] = _json.loads(data.split(b"\r\n\r\n", 1)[1])
            w.close()
        ws._srv.close()
    asyncio.run(go())
    assert len(out["brandmeister"]["servers"]) == 40 and out["tgif"]["talkgroups"][0]["id"] == 31665


# ---------------- DMR through a repeater or duplex hotspot ----------------
def test_dmr_csbk_crc_matches_mmdvmhost():
    from flexdv.modes import dmrlib as D
    # CCRC::addCCITT162 on these 10 bytes (compiled MMDVMHost)
    assert D.crc_ccitt162(bytes.fromhex("b80000000000002f64d1")).hex() == "4a5e"
    assert D.crc_ccitt162(bytes.fromhex("0102030405060708090a")).hex() == "32b4"
    w = D.bits_msb(D.wakeup_burst(3106001, 5))
    assert D.slot_type_decode(w)[:2] == (5, D.DT_CSBK)
    assert D.csbk_decode(w) == bytes.fromhex("b80000000000002f64d1")


def test_dmr_cach_slot_bit():
    import numpy as np
    from flexdv.modes import dmrlib as D
    for tc in (0, 1):
        for at in (0, 1):
            b = D.cach_bits(tc, at).copy()
            assert D.cach_decode(b)[:2] == (tc, at)
            b[D.TACT_POS[3]] ^= 1                     # one error in the TACT: corrected
            assert D.cach_decode(b)[:2] == (tc, at)


def _rpt_idle(cc):
    import numpy as np
    from flexdv.modes import dmrlib as D
    b = np.zeros(264, np.uint8)
    b[D.INFO_POS] = np.random.default_rng(1).integers(0, 2, 196)
    b[D.ST_POS] = D.slot_type_bits(cc, D.DT_IDLE)
    b[D.SYNC_POS] = D.SYNC_BITS["bs_data"]
    return D.bytes_msb(b)


def _rpt_downlink(cc=1, call_slot=2, src=3100099, dst=91, n_voice=30, lead=10, tail=10):
    """A repeater downlink: CACH + burst, TS1/TS2 alternating, idle on the free slot."""
    import numpy as np
    from flexdv.modes import dmrlib as D, ysflib as Y
    lc = D.LC(src=src, dst=dst)
    fr = D.embedded_lc_encode(lc)
    call = [D.bs_burst(D.data_burst(lc, cc, 1), "bs_data")] * 2
    for k in range(n_voice):
        a = [_FakeDmrDev.frame(3 * k + j + 1) for j in range(3)]
        call.append(D.bs_burst(D.voice_burst(a, k % 6, cc, fr), "bs_voice" if k % 6 == 0 else None))
    call += [D.bs_burst(D.data_burst(lc, cc, 2), "bs_data")] * 3
    total = lead + len(call) + tail
    slots = {3 - call_slot: [_rpt_idle(cc)] * total,
             call_slot: [_rpt_idle(cc)] * lead + call + [_rpt_idle(cc)] * tail}
    out = []
    for f in range(total):
        for ts in (1, 2):
            out.append(Y.bytes_to_symbols(D.bytes_msb(D.cach_bits(ts - 1))))
            out.append(Y.bytes_to_symbols(slots[ts][f]))
    return np.concatenate(out)


def _rpt_air(syms, invert=False):
    import numpy as np
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes.dmr import RRC_DMR, SPS
    from flexdv.modes.fsk4 import FskModulator
    mod = FskModulator(RRC_DMR, SPS, level=1.5, invert=invert)
    bb = np.concatenate([mod(syms), mod.flush()])
    return np.real(FmSubcarrier(fc=5100.0, hz_per_unit=1296.0, amp=0.5).modulate_iq(bb)).astype(np.float32)


def _rpt_engine(cfg):
    from flexdv.modes.dmr import DmrEngine
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeDmrAmbe()
    return DmrEngine(ctx), ctx


def test_dmr_repeater_receive_picks_the_timeslot(cfg):
    import numpy as np
    cfg.update({"dmr": {"rf": {"access": "repeater", "timeslot": 2}}})
    for invert in (False, True):
        y = _rpt_air(_rpt_downlink(), invert)
        y = y + 0.04 * np.random.default_rng(3).standard_normal(len(y)).astype(np.float32)
        e, ctx = _rpt_engine(cfg)
        for i in range(0, len(y), 128):
            e.demodulate(e.shape_rx(y[i:i + 128]))
        e.flush_decoder()
        assert ctx.ambe.dev.decoded == [_FakeDmrDev.frame(i) for i in range(1, 91)]
        assert e.status.last_heard == "3100099" and e.diag["rx_slot"] == 2
        assert e.diag["rx_polarity"] == ("inverted" if invert else "normal")
    cfg.update({"dmr": {"rf": {"timeslot": 1}}})                  # the call is on TS2: not ours
    e, ctx = _rpt_engine(cfg)
    y = _rpt_air(_rpt_downlink())
    for i in range(0, len(y), 128):
        e.demodulate(e.shape_rx(y[i:i + 128]))
    assert e.diag["voice_bursts"] == 0 and e.diag["downlink_bursts"] > 100


def _rpt_session(cfg, monkeypatch, Lr=0.037, Lt=0.051, presses=1, judge=None, seed=5, monitor=False):
    """Downlink heard, then key-ups with the repeater judging our timing.  Fake clock."""
    import numpy as np
    import flexdv.modes.dmr as M
    rng = np.random.default_rng(seed)
    T = [100.0]
    monkeypatch.setattr(M.time, "monotonic", lambda: T[0])
    G = 100.0
    d0 = (len(M.RRC_DMR) - 1) // 2
    e, ctx = _rpt_engine(cfg)

    def feed(syms, m):
        y = _rpt_air(syms)
        t0 = G + 0.06 * m
        for i in range(0, len(y), 128):
            end = min(i + 128, len(y))
            T[0] = t0 + end / 24000 + Lr + rng.uniform(0, 0.002)
            a = y[i:end].view(M._Timed)
            a.t = T[0]
            e.demodulate(e.shape_rx(a))
        return m + len(syms) // 288
    m = feed(_rpt_downlink(n_voice=6), 0)
    results = []
    for press in range(presses):
        T[0] += 0.3
        e.transmitting, e._tx_ending = True, False
        e.on_tx_start()
        c0, out = T[0] + 0.01, []
        for j in range(200):
            T[0] = c0 + j * 128 / 24000 + rng.uniform(0, 0.002)
            if j % 15 == 0 and j < 150:
                for _ in range(4):
                    e.encode_voice(np.zeros(160, np.float32))
            if j == 150:
                e.end_tx()
            out.append(e.tx_packet(np.zeros(128, np.float32)))
            if monitor:                                      # the radio passes our own TX back
                a = out[-1].copy().view(M._Timed)
                a.t = c0 + (j + 1) * 128 / 24000 + Lt + Lr
                e.demodulate(e.shape_rx(a))
        out = np.concatenate(out)
        on = np.abs(out) > 0.25
        starts = np.flatnonzero(on[1:] & ~on[:-1]) + 1
        r = ((c0 + (starts - 1 + d0) / 24000 + Lt - (G + (12 * 5 + d0) / 24000)) * 1000) % 60  # vs TS1
        results.append((r, e, out))
        T[0] += 0.05
        e.transmitting = False
        e.rx_resumed()
        m = int(np.ceil((T[0] - Lr - G) / 0.06)) + 1
        slot = 1 if (r[0] < 1.9 or r[0] > 58.1) else 2 if abs(r[0] - 30) < 1.9 else None
        if slot:
            m = feed(_rpt_downlink(call_slot=slot, src=3106001, n_voice=0, lead=1, tail=40), m)
        else:
            m = feed(_rpt_downlink(n_voice=0, lead=60, tail=0), m)
        if cfg.get("dmr", "rf", "tx_timing_locked"):
            break
    return results


def test_dmr_repeater_tx_lands_on_the_slot_grid(cfg, monkeypatch):
    import numpy as np
    cfg.update({"station": {"dmr_id": 3106001},
                "dmr": {"rf": {"access": "repeater", "timeslot": 2, "tx_timing_ms": 29.5, "tx_timing_auto": False}}})
    (r, e, out), = _rpt_session(cfg, monkeypatch, presses=1)
    # Lr + Lt + 2.5 ms filter delays = 90.5 ms; 29.5 ms more = 120 ms = two frames, and the
    # TS2 burst is 30 ms after TS1's: 30 ms after the TS1 grid, every burst, exactly
    assert len(r) >= 15 and np.ptp(r) < 0.01 and abs(r[0] - 30) < 0.3
    assert e.diag["tdma_underruns"] == 0
    on = np.abs(out) > 0.25                                   # RF only during our 27.5 ms bursts
    assert 0.40 < on[np.argmax(on):].mean() < 0.52


def test_dmr_repeater_self_monitor_and_relay_log(cfg, monkeypatch, caplog):
    import logging
    cfg.update({"station": {"dmr_id": 3106001},
                "dmr": {"rf": {"access": "repeater", "timeslot": 2, "tx_timing_ms": 29.5, "tx_timing_auto": False}}})
    with caplog.at_level(logging.INFO):
        (r, e, out), = _rpt_session(cfg, monkeypatch, presses=1, monitor=True)
    # our burst's on-air position against our slot on the downlink, receive latency cancelled
    assert e._last_mon_delay is not None and abs(e._last_mon_delay) < 1
    assert "bursts seen in the receive stream" in caplog.text
    assert "YES, the repeater relayed us" in caplog.text and e.diag["relayed"] == "1/1"
    assert "DMR over timing: burst at sample" in caplog.text


def test_dmr_repeater_self_monitor_corrects_timing_in_one_press(cfg, monkeypatch):
    cfg.update({"station": {"dmr_id": 3106001},
                "dmr": {"rf": {"access": "repeater", "timeslot": 2, "tx_timing_ms": 41.5}}})
    res = _rpt_session(cfg, monkeypatch, presses=3, monitor=True)
    # first press 12 ms late: the monitor sees it and sets 29.5 ms; the second press is relayed
    assert len(res) == 2 and abs(res[-1][0][0] - 30) < 0.5
    assert cfg.get("dmr", "rf", "tx_timing_locked") and abs(cfg.get("dmr", "rf", "tx_timing_ms") - 29.5) < 0.3


def test_dmr_repeater_relay_log_without_monitor(cfg, monkeypatch, caplog):
    import logging
    cfg.update({"station": {"dmr_id": 3106001},
                "dmr": {"rf": {"access": "repeater", "timeslot": 2, "tx_timing_ms": 5.0, "tx_timing_auto": False}}})
    with caplog.at_level(logging.INFO):
        (r, e, out), = _rpt_session(cfg, monkeypatch, presses=1)
    assert e.diag["tx_monitor"] == "not visible"
    assert "NO, the repeater did not decode us" in caplog.text and e.diag["relayed"] == "0/1"


def test_dmr_repeater_timing_found_automatically(cfg, monkeypatch):
    cfg.update({"station": {"dmr_id": 3106001}, "dmr": {"rf": {"access": "repeater", "timeslot": 2}}})
    res = _rpt_session(cfg, monkeypatch, Lr=0.012, Lt=0.020, presses=16)
    assert cfg.get("dmr", "rf", "tx_timing_locked")
    assert abs(res[-1][0][0] - 30) < 1.9                     # last press: on TS2, where it belongs
    assert len(res) <= 14


def test_dmr_repeater_wakes_a_quiet_repeater(cfg):
    import numpy as np
    from flexdv.modes import dmrlib as D, ysflib as Y
    from flexdv.modes.dmr import DmrBurstDemod
    cfg.update({"station": {"dmr_id": 3106001}, "dmr": {"rf": {"access": "repeater", "color_code": 4}}})
    e, ctx = _rpt_engine(cfg)
    e.transmitting = True
    e.on_tx_start()                                          # nothing heard: no slot timing
    assert "wake-up" in e.status.detail and e._tdma is None
    bb = e.modulator.read(len(e.modulator), pad=False)
    z = np.real(e.fm.modulate_iq(bb)).astype(np.float32)
    dm = DmrBurstDemod()
    sym, sign, at = dm.process(e.fm.demodulate(np.concatenate([np.zeros(2000, np.float32), z,
                                                                np.zeros(4000, np.float32)])))[0]
    b = (Y.symbols_to_soft_bits(sym) > 0).astype(np.uint8)
    assert D.slot_type_decode(b)[:2] == (4, D.DT_CSBK)
    assert D.csbk_decode(b)[7:10] == (3106001).to_bytes(3, "big")


def test_dmr_repeater_keeps_its_talkgroup(cfg):
    cfg.update({"station": {"dmr_id": 3106001}, "dmr": {"rf": {"access": "repeater", "talkgroup": 3148, "color_code": 3,
                                                               "learned_cc": 3, "learned_tg": 91}}})
    e, _ = _rpt_engine(cfg)
    assert e._target() == (3148, True) and e._cc_tx() == 3
    cfg.update({"dmr": {"rf": {"access": "simplex"}}})
    assert e._target() == (91, True)


def test_duplex_moves_the_one_slice_to_the_input_while_transmitting(cfg):
    """K5WH: SmartSDR's repeater offset only moves FM modes, and a second slice is not
    wanted.  Duplex access: at PTT the slice is tuned to receive + offset, no transmit
    audio (so no RF) until the radio has answered, and it is tuned back after unkey."""
    cfg.update({"m17": {"rf": {"access": "duplex", "repeater_offset_khz": 5000}}})

    async def go():
        radio = MockRadio()
        radio.emulate_slices = True
        radio.tune_delay = 0.25
        await radio.start()
        ctx = WaveformContext(cfg)
        wf = Waveform(ctx, [M17Engine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        ids = radio.waveforms["FlexDV-M17"]
        tx_id = ids["tx_stream_in_id"]
        radio.status("slice 0 mode=M17 tx=1 client_handle=0x1A2B3C4D RF_frequency=444.450000 in_use=1")
        await asyncio.sleep(0.2)
        out = {"before": wf.describe()["duplex"]}
        radio.status("interlock state=PTT_REQUESTED source=SW tx_client_handle=0x1A2B3C4D")
        for _ in range(20):                                   # 150 ms: still waiting for the tune reply
            radio.send_audio(tx_id, np.zeros(180), wf.udp_port)
            await asyncio.sleep(0.0075)
        held = np.concatenate(radio.received.get(tx_id, [np.zeros(1)]))
        await asyncio.sleep(0.25)
        out["on_input"] = wf.describe()["duplex"]
        n0 = len(radio.received.get(tx_id, []))
        for _ in range(40):
            radio.send_audio(tx_id, np.zeros(180), wf.udp_port)
            await asyncio.sleep(0.0075)
        sending = np.concatenate(radio.received[tx_id][n0:])
        radio.status("interlock state=UNKEY_REQUESTED tx_client_handle=0x1A2B3C4D")
        radio.status("interlock state=READY")
        await asyncio.sleep(0.5)
        out["after"] = (wf.slices[0].rf_mhz, wf._dup)
        await wf.stop()
        return radio.commands, out, held, sending
    cmds, out, held, sending = asyncio.run(go())
    assert out["before"]["tx_mhz"] == 449.45 and not out["before"]["on_input"]
    assert np.max(np.abs(held)) == 0                        # no RF before the radio is on the input
    assert out["on_input"]["on_input"] and np.max(np.abs(sending)) > 0.1
    tunes = [c for c in cmds if c.startswith("slice tune 0")]
    assert tunes[:2] == ["slice tune 0 449.450000", "slice tune 0 444.450000"]
    assert out["after"] == (444.45, None)
    assert not any(c.startswith("slice create") or "repeater_offset_dir" in c for c in cmds)


def test_simplex_and_split_never_retune(cfg):
    from flexdv.modes.dstar import DstarEngine
    for access in ("simplex", "split"):
        cfg.update({"dstar": {"rf": {"access": access, "repeater_offset_khz": 5000}}})
        assert DstarEngine(WaveformContext(cfg)).repeater_offset_khz() == 0.0
    cfg.update({"dstar": {"rf": {"access": "duplex"}}})
    assert DstarEngine(WaveformContext(cfg)).repeater_offset_khz() == 5000.0


def test_old_config_with_an_offset_becomes_duplex(tmp_path):
    import json
    from flexdv.config import Config
    p = tmp_path / "flexdv.json"
    p.write_text(json.dumps({"config_version": 2, "dstar": {"rf": {"repeater_offset_khz": 5000}},
                             "ysf": {"rf": {"repeater_offset_khz": 0}}}))
    c = Config(p)
    assert c.get("dstar", "rf", "access") == "duplex" and c.get("ysf", "rf", "access") == "simplex"


def test_no_duplex_retune_in_network_operation(cfg):
    from flexdv.modes.dstar import DstarEngine
    cfg.update({"dstar": {"operation": "network", "rf": {"access": "duplex", "repeater_offset_khz": 5000}}})
    ctx = WaveformContext(cfg)
    assert DstarEngine(ctx).repeater_offset_khz() == 0.0


def test_rf_power_comes_back_after_network_operation(cfg):
    """K5WH: after network operation the Flex stayed at 0 W in RF operation (restore only
    on a slice mode change, and the saved power was lost when FlexDV restarted)."""
    from flexdv.modes.dmr import DmrEngine
    cfg.update({"dmr": {"operation": "network"}})

    async def session(switch_to_rf: bool):
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeDmrAmbe()
        wf = Waveform(ctx, [DmrEngine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("transmit rfpower=0" if cfg.get("radio", "held_rfpower") else "transmit rfpower=75")
        await asyncio.sleep(0.1)
        radio.status("slice 0 mode=DMR tx=1 client_handle=0x1A2B3C4D RF_frequency=145.510000 in_use=1")
        await asyncio.sleep(0.3)
        if switch_to_rf:
            cfg.update({"dmr": {"operation": "rf"}})
            await wf.apply_operation()                     # what Save does
            await asyncio.sleep(0.1)
        cmds = list(radio.commands)
        return cmds
    cmds = asyncio.run(session(False))
    assert "transmit set rfpower=0" in cmds and cfg.get("radio", "held_rfpower") == "75"
    cmds = asyncio.run(session(True))                       # restarted, then switched to RF
    assert "transmit set rfpower=75" in cmds and cfg.get("radio", "held_rfpower") == ""


def test_brandmeister_refusal_backs_off(cfg, caplog):
    import logging
    from flexdv.net.brandmeister import Brandmeister

    class _T:
        def __init__(self):
            self.sent = []

        def sendto(self, d, *a):
            self.sent.append(d)
    bm = Brandmeister("K5WH", 310600101, "pw", "127.0.0.1")
    bm.transport = _T()
    bm._login()
    with caplog.at_level(logging.ERROR):
        bm.datagram_received(b"RPTACK\x01\x02\x03\x04", None)
        bm.datagram_received(b"MSTNAK" + (310600101).to_bytes(4, "big"), None)
    assert bm.state == "refused" and "the password (RPTK)" in caplog.text and "SSID" in caplog.text


# ---------------- stations heard + RadioID user database ----------------
RADIOID_CSV = """RADIO_ID,CALLSIGN,FIRST_NAME,LAST_NAME,CITY,STATE,COUNTRY
3214094,K5WH,Walter,Holmes,Houston,Texas,United States
3106001,W1AW,Hiram,Maxim,Newington,Connecticut,United States
2340001,G0ABC,Jo,,London,England,United Kingdom
"""
ANYTONE_CSV = """"No.","Radio ID","Callsign","Name","City","State","Country","Remarks","Call Type","Call Alert"
"1","3214094","K5WH","Walter Holmes","Houston","Texas","United States","","Private Call","None"
""" + "".join(f'"{i}","{3100000 + i}","N{i}X","Op {i}","Town","State","United States","","Private Call","None"\n'
              for i in range(2, 150))


def test_userdb_reads_both_csv_layouts_and_looks_up():
    import io
    from flexdv.userdb import UserDb, load_rows_for_test, parse_rows
    rows = list(parse_rows(io.StringIO(ANYTONE_CSV)))
    assert rows[0] == (3214094, "K5WH", "Walter Holmes", "Houston, Texas, United States")
    db = UserDb(None, autostart=False)
    load_rows_for_test(db, "dmr", RADIOID_CSV)
    load_rows_for_test(db, "nxdn", "RADIO_ID,CALLSIGN,FIRST_NAME,LAST_NAME,CITY,STATE,COUNTRY\n3214,K5WH,Walter,Holmes,Houston,Texas,United States\n")
    assert db.lookup("DMR", "3214094") == {"call": "K5WH", "name": "Walter Holmes",
                                           "location": "Houston, Texas, United States", "id": "3214094"}
    assert db.lookup("NXDN", "3214")["name"] == "Walter Holmes"
    assert db.lookup("NXDN", "9999") == {"call": "", "name": "", "location": "", "id": "9999"}
    assert db.lookup("DSTR", "K5WH    /ID51")["name"] == "Walter Holmes"          # by callsign
    assert db.lookup("M17", "G0ABC-1")["location"] == "London, England, United Kingdom"
    assert db.lookup("YSF", "N0CALL")["call"] == "N0CALL" and db.lookup("YSF", "N0CALL")["name"] == ""


def test_userdb_update_falls_back_to_the_mirror(tmp_path):
    from flexdv.userdb import UserDb
    tried = []

    def fetch(url, progress=None):
        tried.append(url)
        if "CraigHead" not in url:
            raise OSError("403")
        p = tmp_path / "dl.csv"
        p.write_text(ANYTONE_CSV)
        if progress:
            progress(len(ANYTONE_CSV))
        return str(p)
    db = UserDb(tmp_path / "u.sqlite", fetch=fetch, autostart=False)
    assert db.age_s() == float("inf")
    db.update()
    st = db.status()
    assert st["counts"] == {"dmr": 149} and "CraigHead" in st["sources"]["dmr"] and not st["running"]
    assert db.age_s() < 5 and db.lookup("DMR", "3100002")["call"] == "N2X"
    again = UserDb(tmp_path / "u.sqlite", fetch=fetch, autostart=False)      # kept on disk
    assert again.lookup("DMR", "3214094")["name"] == "Walter Holmes"


def test_heard_log_merges_an_over_and_looks_up_names(tmp_path):
    import time as _t
    from flexdv.heardlog import HeardLog
    from flexdv.userdb import UserDb, load_rows_for_test
    db = UserDb(None, autostart=False)
    load_rows_for_test(db, "dmr", RADIOID_CSV)
    h = HeardLog(db, tmp_path / "heard.json")
    h.heard("DMR", "3214094", "TG 91", "RF")
    h.heard("DMR", "3214094", "TG 91", "RF")                  # header then embedded LC: one entry
    h.touch("DMR")
    h.heard("DSTR", "W1AW    /ID51", "CQCQCQ", "RF")
    h.heard("DMR", "2340001", "TG 235", "Net")                # a different station: new entry
    d = h.describe()
    assert [e["call"] for e in d["log"]] == ["G0ABC", "W1AW", "K5WH"]
    assert d["log"][2]["name"] == "Walter Holmes" and d["log"][2]["id"] == "3214094"
    assert d["log"][0]["via"] == "Net" and len(d["now"]) == 3
    h.clear()
    assert h.describe()["log"] == []


def test_engines_feed_the_heard_log(cfg):
    from flexdv.heardlog import HeardLog
    from flexdv.userdb import UserDb, load_rows_for_test
    db = UserDb(None, autostart=False)
    load_rows_for_test(db, "dmr", RADIOID_CSV)
    cfg.update({"station": {"dmr_id": 3214094}, "dmr": {"rf": {"talkgroup": 91}}})
    bb = _dmr_air(cfg, 30)
    import numpy as np
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes.dmr import DmrEngine
    ctx = WaveformContext(cfg)
    ctx.ambe, ctx.heard = _FakeDmrAmbe(), HeardLog(db)
    rx = DmrEngine(ctx)
    y = np.real(FmSubcarrier(fc=5150.0, hz_per_unit=1296.0, amp=0.5).modulate_iq(bb)).astype(np.float32)
    y = np.concatenate([np.zeros(3000, np.float32), y, np.zeros(8000, np.float32)])
    for i in range(0, len(y), 128):
        rx.demodulate(rx.shape_rx(y[i:i + 128]))
    rx.flush_decoder()
    log_ = ctx.heard.describe()["log"]
    assert len(log_) == 1 and log_[0]["call"] == "K5WH" and log_[0]["name"] == "Walter Holmes"
    assert log_[0]["dst"] == "TG 91" and log_[0]["via"] == "RF"


def test_web_heard_endpoint(cfg):
    from flexdv.web.server import WebServer
    from flexdv.main import App
    from flexdv.userdb import load_rows_for_test
    import json as _json
    app = App(cfg)
    load_rows_for_test(app.userdb, "dmr", RADIOID_CSV)
    app.ctx.heard.heard("DMR", "3214094", "TG 91", "RF")
    out = {}

    async def go():
        ws = WebServer(app, host="127.0.0.1", port=0)
        await ws.start()
        port = ws._srv.sockets[0].getsockname()[1]
        r, w = await asyncio.open_connection("127.0.0.1", port)
        w.write(b"GET /api/heard HTTP/1.1\r\nHost: x\r\n\r\n")
        await w.drain()
        out["h"] = _json.loads((await r.read()).split(b"\r\n\r\n", 1)[1])
        ws._srv.close()
    asyncio.run(go())
    assert out["h"]["now"][0]["name"] == "Walter Holmes" and out["h"]["db"]["counts"]["dmr"] == 3


def test_userdb_updates_nightly(tmp_path):
    import time as _t
    from flexdv.userdb import UserDb
    db = UserDb(tmp_path / "u.sqlite", autostart=False)
    at3 = _t.mktime(_t.struct_time((2026, 12, 3, 3, 10, 0, 0, 0, -1)))
    at4 = _t.mktime(_t.struct_time((2026, 12, 3, 4, 10, 0, 0, 0, -1)))
    assert db.due(at3) and not db.due(at4)                     # never updated: due at 03:00
    with db._lock:
        db.db.execute("INSERT OR REPLACE INTO meta VALUES ('updated', ?)", (str(_t.time()),))
        db.db.commit()
    assert not db.due(at3)                                     # already done today
    assert db.status()["update_hour"] == 3


def test_waveform_warns_about_another_waveform_slice(cfg, caplog):
    """K5WH: the radio's FreeDV waveform on slice B (FDVU) left FlexDV's D-STAR slice deaf."""
    import logging
    from flexdv.modes.dmr import DmrEngine
    out = {}

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeDmrAmbe()
        wf = Waveform(ctx, [DmrEngine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=DMR tx=1 client_handle=0x1A2B3C4D RF_frequency=441.155000 in_use=1")
        radio.status("slice 1 mode=FDVU tx=0 client_handle=0x1A2B3C4D RF_frequency=14.236000 in_use=1")
        await asyncio.sleep(0.2)
        out["with"] = wf.describe()["conflicts"]
        radio.status("slice 1 mode=USB")
        await asyncio.sleep(0.2)
        out["usb"] = wf.describe()["conflicts"]
        await wf.stop()
    with caplog.at_level(logging.WARNING):
        asyncio.run(go())
    assert out["with"] == [{"slice": 1, "letter": "B", "mode": "FDVU"}] and out["usb"] == []
    assert "slice B is in FDVU, another waveform" in caplog.text


# ---------------- satellite split: downlink slice + uplink slice, full duplex ----------------
def test_satellite_split_roles_follow_the_tx_slice(cfg):
    from flexdv.modes.dstar import DstarEngine
    cfg.update({"dstar": {"rf": {"access": "split"}}})
    out = {}

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeAmbe()
        eng = DstarEngine(ctx)
        wf = Waveform(ctx, [eng], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=DSTR tx=0 client_handle=0x1A2B3C4D RF_frequency=436.888000 "
                     "xit_on=0 xit_freq=0 filter_lo=100 filter_hi=2800 in_use=1")
        await asyncio.sleep(0.2)
        radio.status("slice 1 mode=DSTR tx=1 client_handle=0x1A2B3C4D RF_frequency=145.925000 "
                     "xit_on=0 xit_freq=0 filter_lo=300 filter_hi=3000 in_use=1")
        await asyncio.sleep(0.3)
        out["split"] = wf.describe()["split"]
        out["full_duplex"] = eng.full_duplex
        radio.status("interlock state=PTT_REQUESTED source=SW tx_client_handle=0x1A2B3C4D")
        await asyncio.sleep(0.1)
        out["tx"] = (wf.transmitting, eng.transmitting)
        radio.status("interlock state=UNKEY_REQUESTED tx_client_handle=0x1A2B3C4D")
        radio.status("interlock state=READY")
        await asyncio.sleep(0.1)
        radio.status("slice 0 tx=1")                     # TX moved to the 70 cm slice: roles swap
        radio.status("slice 1 tx=0")
        await asyncio.sleep(0.4)
        out["swapped"] = wf.describe()["split"]
        radio.status("slice 0 mode=USB")                 # one slice left in the mode
        await asyncio.sleep(0.3)
        out["after"] = (wf.describe()["split"], wf.active_slice, eng.full_duplex)
        await wf.stop()
        return radio
    radio = asyncio.run(go())
    assert out["split"]["downlink"] == 0 and out["split"]["uplink"] == 1 and out["full_duplex"]
    assert out["tx"] == (True, True)
    assert "slice set 1 xit_on=1 xit_freq=-5000" in radio.commands and "filt 1 100 2800" in radio.commands
    assert out["swapped"]["downlink"] == 1 and out["swapped"]["uplink"] == 0
    assert "slice set 1 xit_on=0 xit_freq=0" in radio.commands and "filt 1 300 3000" in radio.commands
    assert out["after"] == (None, 1, False)


def test_satellite_split_demux_finds_the_downlink():
    """Both slices on one stream (double packet rate), in any order: the downlink is
    the wide-filter audio."""
    from types import SimpleNamespace
    rng = np.random.default_rng(1)
    box = np.ones(9) / 9                              # ~2.6 kHz low-pass, like a 100-2800 Hz slice filter
    wf = Waveform.__new__(Waveform)
    wf._demux_reset()
    picks, now, seq = [], 0.0, 0
    for wide_parity in (0, 1):                        # whichever parity the radio gives the downlink
        wf._demux_reset()
        for k in range(900):
            for par in (0, 1):
                seq = (seq + 1) & 15
                if rng.random() < 0.02:
                    continue                          # a lost packet doesn't shift the parity
                is_wide = (seq & 1) == wide_parity
                smp = (rng.standard_normal(128).astype(np.float32) * 0.5 if is_wide else
                       np.convolve(rng.standard_normal(136), box, "valid")[:128].astype(np.float32) * 0.9)
                now += 128 / 24000 / 2                # twice the one-slice packet rate
                picks.append((wf._demux(SimpleNamespace(seq=seq), smp, now), is_wide, k))
        assert all(got == want for got, want, k in picks if k > 600)    # ~3 s to be sure of two streams
        picks.clear()

def test_full_duplex_keeps_decoding_while_transmitting(cfg):
    import time as _t
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes.dmr import DmrEngine
    cfg.update({"station": {"dmr_id": 3214094}})
    bb = _dmr_air(cfg, 60)
    y = np.real(FmSubcarrier(fc=5150.0, hz_per_unit=1296.0, amp=0.5).modulate_iq(bb)).astype(np.float32)
    y = np.concatenate([np.zeros(3000, np.float32), y, np.zeros(8000, np.float32)])
    for fdx in (False, True):
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeDmrAmbe()
        eng = DmrEngine(ctx)
        eng.activate()
        eng.full_duplex = fdx
        eng.transmitting = True                        # keyed on the uplink the whole time
        for i in range(0, len(y), 128):
            eng.rx_packet(y[i:i + 128])
            if i % 4096 == 0:
                _t.sleep(0.01)
        _t.sleep(1.0)
        eng.flush_decoder()
        eng.deactivate()
        assert (eng.diag["voice_bursts"] > 15) == fdx


def test_filter_put_back_when_another_program_narrows_it(cfg, caplog):
    """K5WH: the S.A.T controller set the D-STAR downlink slice to 300-3000 Hz: nothing decoded."""
    import logging
    from flexdv.modes.dmr import DmrEngine

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeDmrAmbe()
        wf = Waveform(ctx, [DmrEngine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=DMR tx=1 client_handle=0x1A2B3C4D RF_frequency=436.888000 in_use=1")
        await asyncio.sleep(0.3)
        n0 = radio.commands.count("filt 0 200 10000")
        radio.status("slice 0 filter_lo=200 filter_hi=10000")          # FlexDV's own: left alone
        await asyncio.sleep(0.1)
        radio.status("client 0x5E6F7A8B connected local_ptt=0 client_id=ABC program=SAT\x7fController "
                     "station=Shack\x7fPC", handle=0)
        await asyncio.sleep(0.1)
        for _ in range(6):                                            # someone keeps narrowing it
            radio.status("slice 0 filter_lo=300 filter_hi=3000", handle=0x5E6F7A8B)
            await asyncio.sleep(0.7)
        await wf.stop()
        return radio.commands.count("filt 0 200 10000") - n0
    with caplog.at_level(logging.INFO):
        fixes = asyncio.run(go())
    assert fixes == 4 and "keeps setting slice A's filter to 300..3000 Hz" in caplog.text
    assert "by SAT Controller on Shack PC (0x5E6F7A8B)" in caplog.text
    assert "radio client 0x5E6F7A8B: SAT Controller on Shack PC" in caplog.text


def test_satellite_split_single_stream_drops_nothing():
    """K5WH's SO-131 test: the radio sent only the downlink (normal rate), sometimes a
    few packets back to back.  v0.11.0 took those for pairs and dropped half: holes
    in the audio, D-STAR never locked.  Every packet must get through."""
    from types import SimpleNamespace
    rng = np.random.default_rng(2)
    wf = Waveform.__new__(Waveform)
    wf._demux_reset()
    now, kept, total = 0.0, 0, 0
    for k in range(3000):
        now += 128 / 24000 * (0.05 if k % 50 < 6 else 1.0)    # bursts of back-to-back packets
        pkt = SimpleNamespace(ts_int=0, ts_frac=int(now * 1e12))
        kept += wf._demux(pkt, (rng.standard_normal(128) * 0.5).astype(np.float32), now)
        total += 1
    assert kept == total


def test_satellite_split_bunched_single_stream_is_not_two_streams():
    """K5WH (v0.11.2): network bunching made a 0.5 s count think one slice was two;
    half the downlink was dropped.  One slice, delivered in bunches, keeps everything."""
    from types import SimpleNamespace
    rng = np.random.default_rng(4)
    wf = Waveform.__new__(Waveform)
    wf._demux_reset()
    now, kept, n = 0.0, 0, 0
    for k in range(6000):                               # 32 s of one slice
        # bunches: 12 packets back to back after a 64 ms stall, now and then
        step = 128 / 24000
        now += (step * 12 if k % 40 == 0 else 0.0005) if k % 40 < 12 else step
        kept += wf._demux(SimpleNamespace(seq=k & 15), (rng.standard_normal(128) * 0.5).astype(np.float32), now)
        n += 1
    assert kept == n


def test_filter_sweep_catches_mode_plus_filter_from_another_program(cfg):
    """The S.A.T controller sends the mode again together with a narrow filter."""
    from flexdv.modes.dmr import DmrEngine

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeDmrAmbe()
        wf = Waveform(ctx, [DmrEngine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=DMR tx=1 client_handle=0x1A2B3C4D RF_frequency=436.885000 in_use=1")
        await asyncio.sleep(0.3)
        n0 = radio.commands.count("filt 0 200 10000")
        radio.status("slice 0 mode=DMR filter_lo=-50 filter_hi=2650")          # same mode, narrow filter
        await asyncio.sleep(1.0)
        await wf.stop()
        return radio.commands.count("filt 0 200 10000") - n0
    assert asyncio.run(go()) >= 1


def test_satellite_split_rejoins_the_downlink_block(cfg):
    """SO-131 split: the radio cuts each 128-sample downlink block at sample 16 and sends
    the first 16 at the head of the preceding (uplink-parity) packet, the rest in the
    downlink packet behind 16 quiet samples (K5WH's captures).  Taking only the downlink
    packets left a hole in every block and D-STAR never synced; rejoined, it decodes."""
    from types import SimpleNamespace
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes.dstar import DstarEngine
    cfg.update({"dstar": {"rf": {"my_suffix": "SAT"}}})
    bb = _dstar_air(cfg, 120)
    rng = np.random.default_rng(3)
    y = np.real(FmSubcarrier(fc=5000.0, hz_per_unit=1200.0, amp=0.6).modulate_iq(bb)).astype(np.float32)
    y = np.concatenate([np.zeros(24000 * 4, np.float32), y, np.zeros(4000, np.float32)])  # 4 s to see two streams
    y = (y + 0.02 * rng.standard_normal(len(y))).astype(np.float32)
    fade = np.exp(-np.arange(112) / 8.0).astype(np.float32)
    results = {}
    for rejoin in (False, True):
        wf = Waveform.__new__(Waveform)
        wf._demux_reset()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeAmbe()
        rx = DstarEngine(ctx)
        seq, now = 0, 0.0
        for i in range(0, len(y) - 127, 128):
            blk = y[i:i + 128]
            other = np.concatenate([blk[:16], blk[15] * fade])               # uplink parity: head + fade-out
            down = np.concatenate([1e-3 * rng.standard_normal(16).astype(np.float32), blk[16:]])
            for smp in (other, down):
                seq = (seq + 1) & 15
                now += 128 / 24000 / 2
                pkt = SimpleNamespace(seq=seq)
                if wf._demux(pkt, smp, now):
                    rx.demodulate(rx.shape_rx(wf._splice(pkt, smp) if rejoin else smp))
        rx.flush_decoder()
        results[rejoin] = (len(ctx.ambe.dev.decoded), rx.status.last_heard)
    assert results[False][0] < 10                       # the v0.11.3 behaviour: holes, (almost) nothing
    assert results[True][0] >= 110 and results[True][1] == "K5WH/SAT"


def test_split_rejoin_leaves_an_unsplit_stream_alone():
    from types import SimpleNamespace
    rng = np.random.default_rng(4)
    wf = Waveform.__new__(Waveform)
    wf._demux_reset()
    now, seq, changed = 0.0, 0, 0
    for k in range(1500):
        for wide in (False, True):
            seq = (seq + 1) & 15
            now += 128 / 24000 / 2
            smp = (rng.standard_normal(128) * (0.5 if wide else 0.05)).astype(np.float32)
            pkt = SimpleNamespace(seq=seq)
            if wf._demux(pkt, smp, now):
                changed += not np.array_equal(wf._splice(pkt, smp), smp)
    assert changed == 0                                  # downlink packets don't start quiet: untouched


def test_dstar_duplex_addresses_the_repeater(cfg):
    """K5WH: through a repeater the Flex was heard but never repeated - the header said
    DIRECT.  In duplex FlexDV uses the repeater it has heard (or RPT1/RPT2 as typed)."""
    from flexdv.modes.dstar import DstarEngine
    from flexdv.modes import dstarlib as D
    cfg.update({"dstar": {"rf": {"access": "duplex", "repeater_offset_khz": 5000}}})
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeAmbe()
    e = DstarEngine(ctx)
    assert e.tx_header().rpt1 == "DIRECT"                       # nothing heard yet
    e._heard_header(D.Header(rpt2="W5HN   B", rpt1="W5HN   G", ur="CQCQCQ", my1="KD5ABC"))
    h = e.tx_header()
    assert (h.rpt1, h.rpt2, h.flags[0]) == ("W5HN   B", "W5HN   G", 0x40)
    cfg.update({"dstar": {"rf": {"rpt1": "k5wh b", "rpt2": "K5WH G"}}})
    h = e.tx_header()
    assert (h.rpt1, h.rpt2) == ("K5WH   B", "K5WH   G")
    cfg.update({"dstar": {"rf": {"access": "simplex", "rpt1": ""}}})
    assert e.tx_header().rpt1 == "DIRECT"


def test_dmr_wakeup_press_sends_no_voice_and_asks_to_unkey(cfg):
    """K5WH: a wake-up press kept transmitting for seconds; on one slice that hides the
    repeater coming up.  Only the wake-up goes out, then FlexDV asks the radio to unkey."""
    cfg.update({"station": {"dmr_id": 3214094}, "dmr": {"rf": {"access": "repeater"}}})
    e, _ = _rpt_engine(cfg)
    e._lc = object()                                   # left over from an earlier simplex over
    e._t_ref = None
    e.start_tx()
    assert e.release_ptt and e._lc is None
    n = len(e.modulator)
    e.encode_voice(np.zeros(160, np.float32))
    assert len(e.modulator) == n                       # no voice queued behind the wake-up


def test_dmr_one_press_rekeys_when_the_repeater_comes_up():
    """K5WH: MMDVM logged 'Downlink Activate' on every press - every press was a wake-up,
    because the window to key again was missed.  Now FlexDV keys again by itself as soon as
    the repeater's downlink is heard, and gives up quietly if it never is."""
    from types import SimpleNamespace

    class Api:
        handle = 0x1234
        def __init__(self): self.cmds = []
        async def command(self, c):
            self.cmds.append(c)
            return 0, ""

    class Eng:
        def __init__(self, up_after):
            self.up_after, self.status, self.short = up_after, SimpleNamespace(detail=""), "DMR"
        def repeater_heard_since(self, t):
            return self.up_after is not None and time.monotonic() - t > self.up_after

    async def run(up_after, operator_keys=False, unkey_after=0.0):
        wf = Waveform.__new__(Waveform)
        wf.api, wf.transmitting, wf._rekey_handle = Api(), unkey_after > 0, False
        if unkey_after:
            async def unkey():                       # the radio is slow to drop the wake-up
                await asyncio.sleep(unkey_after)
                wf.transmitting = False
            asyncio.ensure_future(unkey())
        e = Eng(up_after)
        wf.engines, wf.active_mode = {"DMR": e}, "DMR"
        if operator_keys:
            async def key():
                await asyncio.sleep(0.6)
                wf.transmitting = True
            asyncio.ensure_future(key())
        await wf._rekey_when_up(e, time.monotonic(), wait_s=1.0)
        return wf.api.cmds, e.status.detail
    assert asyncio.run(run(0.3)) == (["xmit 1"], "Repeater is up: transmitting (talk now)")
    assert asyncio.run(run(None)) == ([], "Repeater did not answer the wake-up")
    assert asyncio.run(run(5.0, operator_keys=True))[0] == []
    assert asyncio.run(run(1.2, unkey_after=0.9))[0] == ["xmit 1"]      # K5WH v0.18.1


def test_dmr_repeater_uses_the_colour_code_set_on_the_page(cfg):
    cfg.update({"dmr": {"rf": {"access": "repeater", "color_code": 3, "follow_heard": True, "learned_cc": 1}}})
    e, _ = _rpt_engine(cfg)
    assert e._cc_tx() == 3
    cfg.update({"dmr": {"rf": {"access": "simplex"}}})
    assert e._cc_tx() == 1                       # simplex still follows the station heard


def test_transmit_packet_can_carry_the_radio_timestamp(cfg):
    """DMR repeater experiment: answer with the radio's own timestamp in the radio's own
    format (TSI 1 UTC, TSF 2 real-time ps); everything else keeps the old header."""
    from flexdv.flex import vita
    pz = vita.AudioPacketizer(0x81000007)
    d = pz.build(np.zeros(128, np.float32), (1796349994, 651322448000))
    p = vita.parse(d)
    assert d[1] >> 4 == 0x6 and (p.ts_int, p.ts_frac) == (1796349994, 651322448000)
    assert pz.build(np.zeros(128, np.float32))[1] >> 4 == 0x9          # unchanged default
    cfg.update({"dmr": {"rf": {"access": "repeater", "tx_radio_timestamps": True}}})
    e, _ = _rpt_engine(cfg)
    assert e.echo_radio_ts
    cfg.update({"dmr": {"rf": {"access": "simplex"}}})
    assert not e.echo_radio_ts


def test_transmit_buffer_running_dry_is_counted(cfg, caplog):
    """K5WH's MMDVM kept losing Fusion from the Flex: gaps when the modulator ran dry went out
    silently.  They are now counted and logged at the end of the over."""
    import logging
    from flexdv.modes.m17 import M17Engine
    e = M17Engine(WaveformContext(cfg))
    e.start_tx()
    e.modulator.clear()
    e.modulator.write(np.zeros(300, np.float32))
    e.tx_packet(np.zeros(128, np.float32))           # fed
    e.tx_packet(np.zeros(128, np.float32))           # 172 left: fine
    e.tx_packet(np.zeros(128, np.float32))           # 44 left: ran dry
    with caplog.at_level(logging.WARNING):
        e.end_tx()
    assert e._tx_dry[0] == 1 and "ran dry 1 times" in caplog.text


def test_transmit_head_start_is_sent_once(cfg):
    """With radio.tx_lead_ms the radio gets that much signal ahead at key-up (one burst),
    then one answer per packet again."""
    cfg.update({"radio": {"tx_lead_ms": 100}})

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        wf = Waveform(ctx, [M17Engine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        tx_id = radio.waveforms["FlexDV-M17"]["tx_stream_in_id"]
        radio.status("slice 0 mode=M17 tx=1 client_handle=0x1A2B3C4D RF_frequency=441.35 in_use=1")
        await asyncio.sleep(0.2)
        radio.status("interlock state=PTT_REQUESTED source=SW tx_client_handle=0x1A2B3C4D")
        await asyncio.sleep(0.05)
        for _ in range(30):
            radio.send_audio(tx_id, np.zeros(128), wf.udp_port)
            await asyncio.sleep(0.006)
        await asyncio.sleep(0.2)
        got = len(radio.received.get(tx_id, []))
        await wf.stop()
        return got
    got = asyncio.run(go())
    assert 30 + 18 <= got <= 30 + 20          # 100 ms = 19 packets of 128 samples, once


def test_received_frequency_offset_is_measured(cfg, caplog):
    import logging
    e = M17Engine(WaveformContext(cfg))
    k = e.fm.k
    e.status.state = "rx"
    for _ in range(30):
        e._track_offset(np.full(1000, 1500.0 / k, np.float32) + 0.05 * np.random.default_rng(1).standard_normal(1000))
    e.status.state = "idle"
    with caplog.at_level(logging.INFO):
        e._track_offset(np.zeros(10, np.float32))
    assert abs(e.diag["rx_offset_hz"] - 1500) < 30 and "off frequency" in caplog.text


def test_reflector_lists_from_host_files(tmp_path):
    """Pulldowns for D-STAR / Fusion / NXDN / M17: the host files Pi-Star and WPSD use,
    first source that answers, the page's own table first."""
    from flexdv.net.lists import Lists
    files = {"DExtra_Hosts.txt": "# x\nXRF757\t10.0.0.7\nXRF000\t10.0.0.1\n",
             "XLXHosts.txt": "000;10.0.1.0;4004\n",
             "YSFHosts.txt": "87125;America-Link;USA;10.0.2.1;42000;012;\n",
             "NXDNHosts.txt": "65000\t10.0.3.1\t41400\n",
             "M17Hosts.txt": "M17-M17 10.0.4.1 17000\n"}
    seen = []

    def fetch_text(url):
        seen.append(url)
        if "pistar" in url:
            raise OSError("403")                       # first source down: the next one answers
        return files[url.rsplit("/", 1)[1]]
    L = Lists(tmp_path / "lists.json", fetch=lambda u: {}, autostart=False, fetch_text=fetch_text)
    for k in ("dstar_xrf", "dstar_xlx", "ysf_hosts", "nxdn_hosts", "m17_hosts"):
        assert L.refresh(k)
    assert any("refcheck" in u for u in seen)
    d = L.reflectors("dstar", [{"name": "XRF757", "module": "A", "host": "192.0.2.9", "port": 30001}])
    names = [r["name"] for r in d["reflectors"]]
    assert names[0] == "XRF757" and d["reflectors"][0]["own"] and names.count("XRF757") == 1
    assert "XLX000" in names
    assert L.resolve("dstar", "xrf000")["host"] == "10.0.0.1"
    assert L.resolve("ysf", "America Link")["host"] == "10.0.2.1"            # old setting, new spelling
    assert L.resolve("ysf", "87125")["port"] == 42000
    assert L.resolve("nxdn", "TG 65000 World")["host"] == "10.0.3.1"
    assert L.resolve("m17", "M17-M17")["host"] == "10.0.4.1"
    assert L.resolve("m17", "M17-NOPE") == {}
    L2 = Lists(tmp_path / "lists.json", autostart=False)                     # saved copy survives
    assert L2.resolve("nxdn", "65000")["host"] == "10.0.3.1"


def test_dstar_link_list_and_bm_server_places(tmp_path):
    """K5WH: pulldowns for RF too (URCALL link targets incl. REF/DCS), and Brandmeister
    servers that say where they are, so each area can pick the nearest."""
    from flexdv.net.lists import Lists
    files = {"DExtra_Hosts.txt": "XRF757\t10.0.0.7\n", "XLXHosts.txt": "000;10.0.1.0;4004\n",
             "DPlus_Hosts.txt": "REF001\t10.0.5.1\nREF030\t10.0.5.30\n", "DCS_Hosts.txt": "DCS006\t10.0.6.6\n"}
    L = Lists(tmp_path / "l.json", fetch=lambda u: [{"id": 3102, "country": "us", "address": "74.91.114.19"},
                                                     {"id": 2341, "country": "GB", "address": "1.2.3.4"}],
              autostart=False, fetch_text=lambda u: files[u.rsplit("/", 1)[1]])
    for k in ("dstar_xrf", "dstar_xlx", "dstar_ref", "dstar_dcs", "bm_masters"):
        assert L.refresh(k)
    link = {r["name"]: r for r in L.reflectors("dstar_link")["reflectors"]}
    assert link["REF030"]["protocol"] == "dplus" and link["DCS006"]["port"] == 30051 and "XRF757" in link
    assert "REF001" not in [r["name"] for r in L.reflectors("dstar")["reflectors"]]   # network: DExtra only
    sv = {s["id"]: s for s in L.dmr("brandmeister")["servers"]}
    assert sv["3102"]["label"] == "3102 - Dallas, TX" and sv["3102"]["country_name"] == "United States"
    assert sv["2341"]["label"] == "2341 - United Kingdom"


def test_web_page_has_pulldowns_for_every_choice_field():
    page = open(os.path.join(os.path.dirname(__file__), "..", "flexdv", "web", "index.html")).read()
    for k, kind in [("dmr.rf.talkgroup", "dmr-rf-tg"), ("dmr.network.talkgroup", "dmr-tg"),
                    ("dstar.rf.urcall", "dstar-ur"), ("m17.rf.destination", "m17-dest"),
                    ("nxdn.rf.talkgroup", "nxdn-tg"), ("ysf.rf.dg_id_tx", "dgid"),
                    ("dstar.network.reflector", "refl-dstar"), ("ysf.network.reflector", "refl-ysf"),
                    ("nxdn.network.reflector", "refl-nxdn"), ("m17.network.reflector", "refl-m17")]:
        assert f'data-k="{k}" data-pick="{kind}"' in page, k
    assert "<datalist" not in page and 'id="bm-masters"' in page


def test_pistar_host_file_names_and_nxdn_descriptions(tmp_path):
    """K5WH: NXDN and M17 lists were empty: Pi-Star serves NXDN_Hosts.txt, YSF_Hosts.txt and
    M17_Hosts.txt (with an underscore). NXDN names come from Pi-Star's reflector page."""
    from flexdv.net.lists import Lists
    page = ('<table id="nxdn-list"><tbody><tr><td class="num">12</td><td>xreflector</td><td>TG 12</td></tr>'
            '<tr><td class="num">97</td><td>New England &amp; Digital</td><td>TG 97</td></tr></tbody></table>')
    files = {"NXDN_Hosts.txt": "# x\n12\t10.0.0.12\t41400\n97\t10.0.0.97\t41400\n",
             "M17_Hosts.txt": "M17-138\t103.195.7.20\t17000\n",
             "YSF_Hosts.txt": "00026;GB-YorkshireUK;YorkshireNet;78.110.165.36;42005;000;\n",
             "nxdn_reflectors.php": page}

    def fetch_text(url):
        name = url.rsplit("/", 1)[1]
        if name not in files:
            raise OSError("404")
        return files[name]
    L = Lists(None, fetch=lambda u: {}, autostart=False, fetch_text=fetch_text)
    for k in ("nxdn_hosts", "nxdn_names", "m17_hosts", "ysf_hosts"):
        assert L.refresh(k), k
    nx = {r["tg"]: r for r in L.reflectors("nxdn")["reflectors"]}
    assert nx[12]["desc"] == "xreflector" and nx[97]["desc"] == "New England & Digital"
    assert L.reflectors("m17")["reflectors"][0]["name"] == "M17-138"
    assert L.resolve("ysf", "GB-YorkshireUK")["port"] == 42005


def test_lists_cache_folder_is_created(tmp_path):
    """K5WH's Pi logged 'could not save the list cache' (folder missing): the lists were
    downloaded again on every start."""
    from flexdv.net.lists import Lists
    p = tmp_path / "missing" / "flexdv-lists.json"
    L = Lists(p, fetch=lambda u: {}, autostart=False,
              fetch_text=lambda u: "M17-138\t103.195.7.20\t17000\n")
    assert L.refresh("m17_hosts") and p.exists()


def test_page_asks_again_when_lists_are_not_downloaded_yet():
    """A page opened in the first minute after FlexDV starts got empty lists and kept them."""
    page = open(os.path.join(os.path.dirname(__file__), "..", "flexdv", "web", "index.html")).read()
    assert "delete reflLists[mode]" in page and "delete dmrLists[net]" in page


def test_page_pulldowns_have_type_to_search():
    """K5WH: type part of a name or a number (us-amsat, 27417) to narrow any long list."""
    page = open(os.path.join(os.path.dirname(__file__), "..", "flexdv", "web", "index.html")).read()
    assert 'class: "pick-find"' in page and "function buildPick" in page and "localeCompare" in page


def test_bm_login_reports_a_frequency_and_explains_a_config_refusal(caplog):
    """K5WH: Brandmeister refused the login at RPTC; FlexDV sent 000000000 for both frequencies."""
    import struct as _s
    from flexdv.net.brandmeister import Brandmeister

    class T:
        def __init__(self): self.sent = []
        def sendto(self, d, *a): self.sent.append(d)
    b = Brandmeister("K5WH", 321409407, "pw", "1.2.3.4", cc=3, lat=29.76, lon=-95.36)
    t = T(); b.connection_made(t)
    b.datagram_received(b"RPTACK" + b"\x01\x02\x03\x04", None)
    b.datagram_received(b"RPTACK", None)
    rptc = t.sent[-1]
    assert rptc.startswith(b"RPTC") and len(rptc) == 302
    assert rptc[16:25] == b"435000000" and rptc[25:34] == b"435000000"
    with caplog.at_level("ERROR"):
        b.datagram_received(b"MSTNAK" + _s.pack(">I", 321409407), None)
    assert "already logged in elsewhere" in caplog.text and "Hotspot SSID" in caplog.text


def test_reflector_keepalive_stops_cleanly():
    """The Pi logged AttributeError 'NoneType' has no attribute 'sendto' after a link was closed."""
    import asyncio as _a
    from flexdv.net.links import YsfReflector

    async def run():
        r = YsfReflector("K5WH", "127.0.0.1", 42999)
        r.interval = 0.05
        await r.start()
        await r.stop()
        await _a.sleep(0.15)
    _a.run(run())


def test_network_over_ends_at_unkey(cfg):
    """K5WH: in network operation the radio stayed keyed 6-27 s after unkey: the end-of-over
    padding sat in the modulator, which network operation never drains."""
    from flexdv.modes.m17 import M17Engine
    cfg.update({"m17": {"operation": "network"}})
    eng = M17Engine(WaveformContext(cfg))
    eng.start_tx()
    eng.end_tx()
    eng.modulator.write(np.zeros(5000, dtype=np.float32))     # the head-start padding
    out = eng.tx_packet(np.zeros(128, dtype=np.float32))
    assert not out.any() and len(eng.modulator) == 0
    eng._tx_end_time -= 1.0
    assert eng.tx_finished()


def test_station_page_fills_coordinates_from_grid_square():
    page = open(os.path.join(os.path.dirname(__file__), "..", "flexdv", "web", "index.html")).read()
    assert 'id="grid-in"' in page and "function gridToLatLon" in page


class _FakeNet:
    def __init__(self, cli):
        self.cli = cli

    def client(self, mode):
        return self.cli


def test_ysf_network_round_trip(cfg):
    """Fusion to and from a YSF reflector: header, voice and terminator frames go out as
    YSFD packets, and the same frames coming back are decoded as a received over."""
    from flexdv.modes.ysf import YsfEngine
    from flexdv.net.links import YsfReflector
    cfg.update({"station": {"callsign": "K5WH"}, "ysf": {"operation": "network"}})
    sent = []
    cli = YsfReflector("K5WH", "127.0.0.1")
    cli.state, cli.transport = "linked", object()
    cli._send = sent.append
    ctx = WaveformContext(cfg)
    ctx.net = _FakeNet(cli)
    tx = YsfEngine(ctx)
    tx.start_tx()
    for _ in range(12):
        tx.encode_voice(np.zeros(160, dtype=np.float32))
    tx.end_tx()
    assert len(sent) == 1 + 3 + 1                      # header, 3 voice frames (12 AMBE -> 15), terminator
    assert all(len(p) == 155 and p.startswith(b"YSFD") for p in sent)
    assert sent[0][4:14] == b"K5WH      " and sent[-1][34] & 1 and sent[1][34] >> 1 == 1
    rx = YsfEngine(WaveformContext(cfg))
    for p in sent:
        rx.net_ysf(p[35:155], p[14:24].decode().strip(), bool(p[34] & 1))
    assert rx.diag["headers_ok"] == 1 and rx.diag["voice_frames"] == 3 and rx.status.state == "idle"


def test_nxdn_network_round_trip(cfg):
    from flexdv.modes.nxdn import NxdnEngine
    from flexdv.net.links import NxdnReflector
    cfg.update({"nxdn": {"operation": "network", "rf": {"nxdn_id": 1234}}})
    sent = []
    cli = NxdnReflector("K5WH", 65000, "127.0.0.1")
    cli.state, cli.transport = "linked TG 65000", object()
    cli._send = sent.append
    ctx = WaveformContext(cfg)
    ctx.net = _FakeNet(cli)
    tx = NxdnEngine(ctx)
    tx.start_tx()
    for _ in range(8):
        tx.encode_voice(np.zeros(160, dtype=np.float32))
    tx.end_tx()
    assert all(len(p) == 43 and p.startswith(b"NXDND") for p in sent)
    assert sent[0][5:9] == bytes((0x04, 0xD2, 0xFD, 0xE8)) and sent[0][9] == 0x05     # group + header
    assert sent[-1][9] == 0x09 and len(sent) == 2 + 2 + 2                            # trailer
    rx = NxdnEngine(WaveformContext(cfg))
    states = []
    for p in sent:
        rx.net_nxdn(p[5] << 8 | p[6], p[7] << 8 | p[8], p[9], p[10:43])
        states.append(rx.status.state)
    assert states[0] == "rx" and states[-1] == "idle" and rx.diag["voice_frames"] == 2


def test_dextra_transmit_packets_and_header_receive(cfg):
    from flexdv.modes import dstarlib as D
    from flexdv.modes.dstar import DstarEngine
    from flexdv.net.links import DExtraReflector
    cfg.update({"station": {"callsign": "K5WH"}, "dstar": {"operation": "network"}})
    sent = []
    cli = DExtraReflector("K5WH", "C", "127.0.0.1", reflector="XRFSAT")
    cli.state, cli.transport = "linked C", object()
    cli._send = sent.append
    ctx = WaveformContext(cfg)
    ctx.net = _FakeNet(cli)
    tx = DstarEngine(ctx)
    tx.start_tx()
    for _ in range(25):
        tx.encode_voice(np.zeros(160, dtype=np.float32))
    tx.end_tx()
    hdr = sent[0]
    assert len(hdr) == 56 and hdr[:5] == b"DSVT\x10" and hdr[14] == 0x80
    h = D.Header.from_bytes(hdr[15:56])
    assert D.Header.crc_ok(hdr[15:56]) and h.rpt1 == "K5WH   B" and h.rpt2 == "XRFSAT C" and h.my1 == "K5WH"
    voice = [p for p in sent if p[4] == 0x20]
    assert len(voice) == 26 and all(len(p) == 27 and p[12:14] == hdr[12:14] for p in voice)
    assert voice[0][24:27] == D.DATA_SYNC and voice[21][14] == 0 and voice[-1][14] & 0x40
    got = []
    class L:
        def net_dstar_header(self, hh): got.append(hh)
        def net_ambe(self, *a, **k): got.append(a)
    cli.listener = L()
    cli.handle(hdr)
    cli.handle(voice[1])
    assert got[0].my1 == "K5WH" and len(got) == 2


def test_diagnostics_page_shows_the_log_address():
    page = open(os.path.join(os.path.dirname(__file__), "..", "flexdv", "web", "index.html")).read()
    assert 'id="log-url"' in page and 'location.origin + "/api/log"' in page and 'id="log-copy"' in page


def test_nxdn_repeater_uses_the_chosen_talkgroup_not_the_gateway_one(cfg):
    """K5WH: through the repeater FlexDV followed TG 9999 (NXDNGateway's 'not linked'
    announcement); keying 9999 unlinks. Duplex always uses the talkgroup chosen."""
    from flexdv.modes.nxdn import NxdnEngine
    cfg.update({"nxdn": {"rf": {"nxdn_id": 3673, "talkgroup": 31665, "access": "duplex", "follow_heard": True,
                                "learned_ran": 3, "learned_tg": 9999}}})
    e = NxdnEngine(WaveformContext(cfg))
    assert e._tg() == 31665 and e._ran() == 3
    cfg.update({"nxdn": {"rf": {"access": "simplex", "learned_tg": 9999}}})
    assert e._tg() == 31665                       # never 9999
    cfg.update({"nxdn": {"rf": {"learned_tg": 200}}})
    assert e._tg() == 200                         # simplex: follow the station heard


def test_nxdn_receive_filter_keeps_repeater_announcements(cfg):
    """K5WH: an option to always hear TG 9999 (the gateway's announcements) whatever talkgroup."""
    import numpy as _np
    from flexdv.modes import nxdnlib as N
    from flexdv.modes.nxdn import NxdnEngine
    from flexdv.net.links import NxdnReflector
    cfg.update({"nxdn": {"operation": "network", "rf": {"rx_tg_only": True, "hear_gateway": True}}})
    cli = NxdnReflector("K5WH", 65000, "127.0.0.1")
    ctx = WaveformContext(cfg)
    ctx.net = _FakeNet(cli)
    e = NxdnEngine(ctx)
    played = []
    e._queue_decode = played.append
    u = [_np.zeros(49, dtype=_np.uint8)] * 4

    def over(dst):
        played.clear()
        call = N.VCall(src=7872, dst=dst)
        e.net_nxdn(7872, dst, 1, N.net_header(1, call))
        e.net_nxdn(7872, dst, 1, N.net_voice(1, call, 0, u))
        e.net_nxdn(7872, dst, 1, N.net_header(1, N.VCall(src=7872, dst=dst, msg=N.MSG_TX_REL)))
        return len(played)
    assert over(65000) == 4 and over(9999) == 4 and over(31665) == 0
    cfg.update({"nxdn": {"rf": {"hear_gateway": False}}})
    assert over(9999) == 0
    cfg.update({"nxdn": {"rf": {"rx_tg_only": False}}})
    assert over(31665) == 4


def test_dmr_receive_filter(cfg):
    """K5WH: Receive 'all talkgroups' or 'talkgroup chosen only' for DMR as for NXDN, with
    private calls to your own ID still heard."""
    from flexdv.modes import dmrlib as D
    from flexdv.modes.dmr import DmrEngine
    cfg.update({"station": {"dmr_id": 3214094},
                "dmr": {"rf": {"talkgroup": 3100, "rx_tg_only": True, "hear_private": True},
                        "network": {"talkgroup": 9050}}})
    e = DmrEngine(WaveformContext(cfg))
    played = []
    e._queue_decode = played.append

    def rf_over(dst, group=True):
        played.clear()
        e._start_over(D.LC(src=1234567, dst=dst, flco=D.FLCO_GROUP if group else D.FLCO_PRIVATE), 1)
        e._voice(np.zeros(264, dtype=np.uint8))
        return len(played)
    assert rf_over(3100) == 3 and rf_over(91) == 0 and rf_over(3214094, group=False) == 3
    cfg.update({"dmr": {"rf": {"hear_private": False}}})
    assert rf_over(3214094, group=False) == 0
    cfg.update({"dmr": {"rf": {"rx_tg_only": False}}})
    assert rf_over(91) == 3
    cfg.update({"dmr": {"operation": "network", "rf": {"rx_tg_only": True}}})
    e2 = DmrEngine(WaveformContext(cfg))
    e2.net_ambe(1234567, 91, [bytes(9)], end=False)
    e2.net_ambe(1234567, 9050, [bytes(9)], end=False)
    assert e2._netq.qsize() == 1


# ---- P25 ---------------------------------------------------------------------------------
class _FakeImbe:
    """Stands in for the software IMBE vocoder: numbered frames out, frames recorded in."""

    def __init__(self):
        self.n, self.decoded = 0, []

    @staticmethod
    def frame(i):
        return bytes((i & 0xFF, (i * 7) & 0xFF, 0x5A, 0xA5, 1, 2, 3, 4, 5, 6, (i * 13) & 0xFF))

    def encode(self, pcm):
        self.n += 1
        return self.frame(self.n)

    def decode(self, v):
        self.decoded.append(bytes(v))
        return np.zeros(160, dtype=np.float32)


def test_p25_frames_match_mmdvmhost():
    """HDU, LDU1, LDU2 and TDU bit for bit as MMDVMHost builds them (NAC 293, ID 3214094 -> TG 10200,
    the same IMBE frame nine times), captured from MMDVMHost's own P25NID/P25Data/P25Audio."""
    from flexdv.modes import p25lib as P
    imbe = bytes((0x11 * i + 3) & 0xFF for i in range(11))
    lc = P.LinkControl(src=3214094, dst=10200)
    assert P.hdu_frame(0x293, lc).hex().startswith(
        "5575f5ff77ff29300eced77e00708000000200000000000000000200000000000000000200000000000000000a371800")
    assert P.ldu_frame(P.DUID_LDU1, 0x293, [imbe] * 9, lc).hex().startswith(
        "5575f5ff77ff2935567bcb194d0dc694b3d2a4a7a1e65fcdb437d23d5500b1d08c694b3e4a4a7a1e65fcdb437e43d55")
    assert P.ldu_frame(P.DUID_LDU2, 0x293, [imbe] * 9).hex().startswith(
        "5575f5ff77ff293abaa4efb09a8ac694b3d2a4a7a1e65fcdb437d23d5500b1d08c694b3e4a4a7a1e65fcdb437e43d55")
    assert P.tdu_frame(0x293).hex() == "5575f5ff77ff29333a5ddca33b5b80000002"


def test_p25_fec_corrects_errors():
    from flexdv.modes import p25lib as P
    from flexdv.modes.ysflib import bits_msb
    rng = np.random.default_rng(5)
    code = P.rs_encode(list(rng.integers(0, 64, 12)), 24)
    bad = list(code)
    for p in rng.choice(24, 6, replace=False):
        bad[p] ^= int(rng.integers(1, 64))
    assert P.rs_decode(bad, 12)[0] == code[:12]
    imbe = [_FakeImbe.frame(i) for i in range(9)]
    f = bits_msb(P.ldu_frame(P.DUID_LDU1, 0x293, imbe, P.LinkControl(src=1234567, dst=10200)))
    for k, (a, b) in enumerate(P.IMBE_REGIONS):           # one bit error in every voice frame
        f[P.positions(a, b)[5 + k]] ^= 1
    f[P.positions(410, 452)[3]] ^= 1                        # and one in the link control
    got = P.ldu_decode(f, P.DUID_LDU1)
    assert got.imbe == imbe and got.lc.src == 1234567 and got.lc.dst == 10200
    assert P.nid_decode(P.get(f, *P.NID_REGION))[:2] == (0x293, P.DUID_LDU1)


def _p25_air(cfg, n):
    from flexdv.modes.p25 import P25Engine
    tx = P25Engine(WaveformContext(cfg))
    tx._enc = tx._dec = _FakeImbe()
    tx.start_tx()
    parts = []
    for _ in range(n):
        tx.encode_voice(np.zeros(160, np.float32))
        parts.append(tx.modulator.read(len(tx.modulator), pad=False))
    tx.end_tx()
    parts.append(tx.modulator.read(len(tx.modulator), pad=False))
    return np.concatenate(parts)


def _p25_rx(cfg, bb, skip=0, invert=False, noise=0.04):
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes.p25 import P25Engine
    x = np.interp(np.arange(len(bb)) - 0.3, np.arange(len(bb)), bb) * (-1 if invert else 1)
    fm = FmSubcarrier(fc=5150.0, hz_per_unit=1200.0, amp=0.5)
    y = np.concatenate([np.zeros(3000, np.float32), np.real(fm.modulate_iq(x)).astype(np.float32),
                        np.zeros(8000, np.float32)])
    y = (y + noise * np.random.default_rng(2).standard_normal(len(y))).astype(np.float32)[skip:]
    rx = P25Engine(WaveformContext(cfg))
    fake = _FakeImbe()
    rx._enc = rx._dec = fake
    for i in range(0, len(y), 128):
        rx.demodulate(rx.shape_rx(y[i:i + 128]))
    rx.flush_decoder()
    return rx, fake.decoded


def test_p25_rf_loopback(cfg):
    cfg.update({"station": {"dmr_id": 3214094}, "p25": {"rf": {"talkgroup": 10200, "nac": 0x293}}})
    bb = _p25_air(cfg, 90)                                  # 10 LDUs
    rx, got = _p25_rx(cfg, bb)
    assert got == [_FakeImbe.frame(i) for i in range(1, 91)]
    assert rx.diag["headers_ok"] == 1 and rx.diag["ldu"] == 10 and rx.diag["last_nac"] == "293"
    assert rx.status.last_heard == "3214094" and rx.status.last_heard_dest == "TG 10200"
    assert rx.status.state == "idle"                        # terminator seen


def test_p25_inverted_and_late_entry_and_noise(cfg):
    cfg.update({"station": {"dmr_id": 3214094}})
    bb = _p25_air(cfg, 90)
    rx, got = _p25_rx(cfg, bb, invert=True)
    assert len(got) == 90 and rx.diag["rx_polarity"] == "inverted"
    rx, got = _p25_rx(cfg, bb, skip=25000)
    assert rx.diag["late_entry"] == 1 and len(got) >= 45 and rx.status.last_heard == "3214094"
    rx, got = _p25_rx(cfg, np.zeros(24000 * 5, np.float32), noise=0.3)
    assert got == [] and rx.diag["ldu"] == 0


def test_p25_network_round_trip(cfg):
    from flexdv.modes.p25 import P25Engine
    from flexdv.net.links import P25Reflector
    cfg.update({"station": {"dmr_id": 3214094}, "p25": {"operation": "network"}})
    sent = []
    cli = P25Reflector("K5WH", 10200, "127.0.0.1")
    cli.state, cli.transport = "linked TG 10200", object()
    cli._send = sent.append
    ctx = WaveformContext(cfg)
    ctx.net = _FakeNet(cli)
    tx = P25Engine(ctx)
    tx._enc = tx._dec = _FakeImbe()
    tx.start_tx()
    for _ in range(20):
        tx.encode_voice(np.zeros(160, np.float32))
    tx.end_tx()
    assert [p[0] for p in sent[:9]] == list(range(0x62, 0x6B)) and sent[9][0] == 0x6B
    assert len(sent) == 27 + 1 and sent[-1][0] == 0x80
    assert sent[3][1:4] == (10200).to_bytes(3, "big") and sent[4][1:4] == (3214094).to_bytes(3, "big")
    assert [len(p) for p in sent[:9]] == [22, 14, 17, 17, 17, 17, 17, 17, 16]
    rx = P25Engine(WaveformContext(cfg))
    fake = _FakeImbe()
    rx._enc = rx._dec = fake
    rx.ctx.net = _FakeNet(cli)
    cli.listener = rx
    for p in sent:
        cli.handle(p)
    rx.flush_decoder()
    assert fake.decoded[:20] == [_FakeImbe.frame(i) for i in range(1, 21)] and len(fake.decoded) == 27
    assert rx.status.last_heard == "3214094" and rx.status.state == "idle"


def test_p25_imbe_vocoder_builds_and_runs(tmp_path, monkeypatch):
    """The software IMBE vocoder (native/imbe) builds with g++ and passes a tone through."""
    import shutil
    if not shutil.which("g++"):
        return
    from flexdv.modes import imbelib
    monkeypatch.setenv("FLEXDV_CONFIG", str(tmp_path / "c.json"))
    monkeypatch.delenv("LIBIMBE", raising=False)
    monkeypatch.setattr(imbelib, "_lib", None)
    monkeypatch.setattr(imbelib, "_candidates", lambda: [tmp_path / "libimbe.so"])
    e, d = imbelib.Vocoder(), imbelib.Vocoder()
    t = np.arange(160 * 40) / 8000
    x = 0.3 * np.sin(2 * np.pi * 500 * t)
    y = np.concatenate([d.decode(e.encode(x[i * 160:(i + 1) * 160])) for i in range(40)])[1600:]
    assert len(e.encode(x[:160])) == 11
    spec = np.abs(np.fft.rfft(y[:4096]))
    assert abs(np.argmax(spec) * 8000 / 4096 - 500) < 40


def test_waveform_registers_p25_and_sets_up_the_slice(cfg):
    from flexdv.modes.p25 import P25Engine

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        eng = P25Engine(ctx)
        eng._enc = eng._dec = _FakeImbe()
        wf = Waveform(ctx, [eng], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=P25 tx=1 client_handle=0x1A2B3C4D RF_frequency=145.590000 "
                     "agc_mode=med agc_threshold=65 in_use=1")
        await asyncio.sleep(0.3)
        await wf.stop()
        return radio
    radio = asyncio.run(go())
    assert any("mode=P25" in c and "underlying_mode=DIGU" in c for c in radio.commands)
    assert "slice set 0 xit_on=1 xit_freq=-5000" in radio.commands


def test_p25_config_and_page():
    from flexdv.config import DEFAULTS, validate
    assert DEFAULTS["modes"]["P25"] and DEFAULTS["p25"]["rf"]["nac"] == 0x293
    assert validate({"p25": {"rf": {"nac": 0x1000}}}) and not validate({"p25": {"rf": {"nac": 0xF7E}}})
    page = open(os.path.join(os.path.dirname(__file__), "..", "flexdv", "web", "index.html")).read()
    for k in ('data-k="p25.rf.nac" data-hex', 'data-k="p25.rf.talkgroup" data-pick="p25-tg"',
              'data-k="p25.network.reflector" data-pick="refl-p25"', 'id="p25-rows"', '["p25","P25"]'):
        assert k in page, k


def test_switching_rf_to_network_on_the_page_links_at_save(cfg):
    """K5WH: P25 selected in RF operation, then set to Network and saved: nothing linked
    ('not linked (not started)') until the mode was selected again."""
    from flexdv.net.manager import NetworkManager

    class Cli:
        listener, state = None, "linking"

        async def start(self): self.state = "linked"

        async def stop(self): self.state = "stopped"

    class Eng:
        network_mode = False

    async def go():
        mgr = NetworkManager(WaveformContext(cfg))
        mgr._build = lambda mode: Cli()
        eng = Eng()
        mgr.mode_selected("P25", eng)
        await asyncio.sleep(0.05)
        assert mgr.active is None
        eng.network_mode = True                     # the page saves Network
        await mgr.reconnect()
        await asyncio.sleep(0.05)
        assert mgr.active_mode == "P25" and mgr.active.state == "linked"
        mgr.deselect()                              # slice leaves FlexDV's modes
        await asyncio.sleep(0.05)
        assert mgr.active is None
        await mgr.reconnect()
        assert mgr.active is None
    asyncio.run(go())


def test_duplex_with_no_offset_is_reported(cfg):
    """K5WH: P25 set to Duplex with the offset left at 0 kHz looked stuck on simplex."""
    from flexdv.modes.p25 import P25Engine
    cfg.update({"p25": {"rf": {"access": "duplex", "repeater_offset_khz": 0}}})

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        eng = P25Engine(ctx)
        eng._enc = eng._dec = _FakeImbe()
        wf = Waveform(ctx, [eng], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=P25 tx=1 client_handle=0x1A2B3C4D RF_frequency=444.450000 in_use=1")
        await asyncio.sleep(0.3)
        err = wf.dup_error
        cfg.update({"p25": {"rf": {"repeater_offset_khz": 5000}}})
        await wf.set_repeater_offset()
        await wf.stop()
        return err, wf.dup_error
    err, after = asyncio.run(go())
    assert "repeater offset is 0 kHz" in err and after == ""
    page = open(os.path.join(os.path.dirname(__file__), "..", "flexdv", "web", "index.html")).read()
    assert "dupwarn" in page and "f >= 420 && f < 450 ? 5000" in page


def test_transmit_timing_report_flags_delays_longer_than_the_head_start(cfg, caplog):
    """K5WH, Fusion through the repeater: low BER but 'transmission lost' mid-over."""
    cfg.update({"radio": {"tx_lead_ms": 100}})
    wf = Waveform(WaveformContext(cfg), [], "127.0.0.1")
    pts, n, t = [], 0, 100.0
    for k in range(400):
        n += 128
        t += 128 / 24000
        if k == 200:
            t += 0.15                          # one 150 ms hold-up
        pts.append((t, n))
    wf._txrate = {"n": n, "pts": pts}
    with caplog.at_level("INFO"):
        wf._report_tx_jitter("YSF")
    assert "1 time(s) longer than the head start" in caplog.text


def test_ysf_vw_rf_loopback_and_frame_layout(cfg):
    """Fusion VW (Voice Wide): five IMBE frames per frame with P25's FEC, DT 3 in the FICH;
    received and decoded through the IMBE vocoder, DN still received as before."""
    from flexdv.dsp import FmSubcarrier
    from flexdv.modes import p25lib as P
    from flexdv.modes import ysflib as Y
    from flexdv.modes.ysf import YsfEngine
    cfg.update({"station": {"callsign": "K5WH"}, "ysf": {"voice_mode": "vw"}})
    ctx = WaveformContext(cfg)
    ctx.ambe = _FakeYsfAmbe()
    tx = YsfEngine(ctx)
    tx._imbe_enc = tx._imbe_dec = _FakeImbe()
    tx.start_tx()
    parts = []
    for _ in range(50):
        tx.encode_voice(np.zeros(160, np.float32))
        parts.append(tx.modulator.read(len(tx.modulator), pad=False))
    tx.end_tx()
    parts.append(tx.modulator.read(len(tx.modulator), pad=False))
    bb = np.concatenate(parts)
    assert ctx.ambe.dev.n == 0                         # the AMBE stick was not used
    # frame layout: VCH k = the P25 IMBE coding of frame k at byte 18k of the payload
    f = Y.frame(tx._fich(Y.FI_COMM, 0), tx._vw_payload([_FakeImbe.frame(i) for i in range(5)]))
    fich, _ = Y.fich_decode(Y.bits_msb(f[5:30]).astype(np.float32) * 2 - 1)
    assert fich.dt == Y.DT_VW and fich.ft == 6
    assert f[30 + 18:30 + 36] == Y.bytes_msb(P.imbe_encode(_FakeImbe.frame(1)))
    # through the air
    x = np.interp(np.arange(len(bb)) - 0.3, np.arange(len(bb)), bb)
    fm = FmSubcarrier(fc=5150.0, hz_per_unit=1800.0, amp=0.5)
    y = np.concatenate([np.zeros(3000, np.float32), np.real(fm.modulate_iq(x)).astype(np.float32),
                        np.zeros(6000, np.float32)])
    y = (y + 0.05 * np.random.default_rng(2).standard_normal(len(y))).astype(np.float32)
    rctx = WaveformContext(cfg)
    rctx.ambe = _FakeYsfAmbe()
    rx = YsfEngine(rctx)
    fake = _FakeImbe()
    rx._imbe_enc = rx._imbe_dec = fake
    for i in range(0, len(y), 128):
        rx.demodulate(rx.shape_rx(y[i:i + 128]))
    rx.flush_decoder()
    assert fake.decoded == [_FakeImbe.frame(i) for i in range(1, 51)]
    assert rx.diag["vw_frames"] == 10 and rx.status.last_heard == "K5WH" and rx.status.state == "idle"


def test_ysf_vw_network_frames(cfg):
    from flexdv.modes import ysflib as Y
    from flexdv.modes.ysf import YsfEngine
    from flexdv.net.links import YsfReflector
    cfg.update({"station": {"callsign": "K5WH"}, "ysf": {"operation": "network", "voice_mode": "vw"}})
    sent = []
    cli = YsfReflector("K5WH", "127.0.0.1")
    cli.state, cli.transport = "linked", object()
    cli._send = sent.append
    ctx = WaveformContext(cfg)
    ctx.net = _FakeNet(cli)
    tx = YsfEngine(ctx)
    tx._imbe_enc = tx._imbe_dec = _FakeImbe()
    tx.start_tx()
    for _ in range(10):
        tx.encode_voice(np.zeros(160, np.float32))
    tx.end_tx()
    assert len(sent) == 4                              # header, 2 voice frames, terminator
    rx = YsfEngine(WaveformContext(cfg))
    fake = _FakeImbe()
    rx._imbe_enc = rx._imbe_dec = fake
    for p in sent:
        rx.net_ysf(p[35:155], p[14:24].decode().strip(), bool(p[34] & 1))
    rx.flush_decoder()
    assert fake.decoded == [_FakeImbe.frame(i) for i in range(1, 11)] and rx.status.state == "idle"


def test_dmr_repeater_keeps_a_timing_that_works_half_the_time(cfg):
    """K5WH v0.18.2: 45 ms was relayed on 4 of 8 overs, then two misses in a row moved it."""
    cfg.update({"station": {"dmr_id": 3106001},
                "dmr": {"rf": {"access": "repeater", "tx_timing_ms": 45.0, "tx_timing_locked": True}}})
    e, _ = _rpt_engine(cfg)
    feat = {"tx_phase": 10.0, "rx_tx_phase": 3.0, "ref_rx_phase": 50.0, "pkt": 128,
            "spread_ms": 0.1, "age_ms": 300.0, "first_ms": 275.0}
    for ok in (True, False, True, True, False, False, False):
        e._cal = {"src": 3106001, "off": 45.0, "end": 1.0, "feat": feat}
        if ok:
            e._cal_evidence(3106001, 2)
        else:
            e._cal_fail("it went quiet")
    assert cfg.get("dmr", "rf", "tx_timing_ms") == 45.0 and cfg.get("dmr", "rf", "tx_timing_locked")
    for _ in range(4):                                   # 3 of 11: below a third, search again
        e._cal = {"src": 3106001, "off": 45.0, "end": 1.0}
        e._cal_fail("it went quiet")
    assert cfg.get("dmr", "rf", "tx_timing_ms") == 47.5


def test_dmr_repeater_first_slot_seen_is_where_we_landed(cfg, monkeypatch):
    """K5WH's gateway copies each over back from the network on the other slot, about
    0.2 s after the repeater's own RF repeat ends: the first slot seen is the RF one."""
    import flexdv.modes.dmr as M
    T = [100.0]
    monkeypatch.setattr(M.time, "monotonic", lambda: T[0])
    cfg.update({"station": {"dmr_id": 3106001},
                "dmr": {"rf": {"access": "repeater", "timeslot": 2, "tx_timing_ms": 15.0, "tx_timing_locked": True}}})
    e, _ = _rpt_engine(cfg)
    e._cal = {"src": 3106001, "off": 15.0, "end": T[0]}
    e._cal_evidence(3106001, 2)                      # RF on our slot first...
    e._cal_evidence(3106001, 1)                      # ...then the network copy: ignored
    assert cfg.get("dmr", "rf", "tx_timing_ms") == 15.0 and e._cal is None
    for _ in range(2):                               # twice in a row on the other slot
        e._cal = {"src": 3106001, "off": 15.0, "end": T[0]}
        e._cal_evidence(3106001, 1)
        e._cal_evidence(3106001, 2)
    assert cfg.get("dmr", "rf", "tx_timing_ms") == 45.0
    cfg.update({"dmr": {"rf": {"tx_timing_ms": 15.0, "tx_timing_auto": False}}})
    for _ in range(3):                               # automatic timing off: never moves
        e._cal = {"src": 3106001, "off": 15.0, "end": T[0]}
        e._cal_evidence(3106001, 1)
    assert cfg.get("dmr", "rf", "tx_timing_ms") == 15.0


def test_dmr_repeater_rebases_an_unsteady_transmit_clock(cfg, monkeypatch, caplog):
    import logging
    import numpy as np
    import flexdv.modes.dmr as M
    T = [100.0]
    monkeypatch.setattr(M.time, "monotonic", lambda: T[0])
    cfg.update({"station": {"dmr_id": 3106001}, "dmr": {"rf": {"access": "repeater", "timeslot": 2}}})
    e, _ = _rpt_engine(cfg)
    e._t_ref, e._t_ref_seen = 99.9, 99.9
    e._rxlog.append((99.9, 0))
    e.transmitting = True
    e.on_tx_start()
    assert e._tdma is not None
    with caplog.at_level(logging.INFO):
        for j in range(60):
            # first packet on time, then the stream stalls 51 ms and stays behind
            T[0] = 100.0 + j * 128 / 24000 + (0.0 if j == 0 else 0.051)
            e.tx_packet(np.zeros(128, np.float32))
    assert "measuring it again" in caplog.text
    assert abs(e._tdma["b0"] - (100.051)) < 0.001


def test_dmr_repeater_slot_vote_overrides_a_bad_cach(cfg):
    """K5WH v0.18.3: same timing, relayed on slot 2 one key-up and slot 1 the next."""
    cfg.update({"dmr": {"rf": {"access": "repeater", "timeslot": 2}}})
    e, _ = _rpt_engine(cfg)
    # downlink bursts every 30 ms alternating TS1/TS2; our slot (TS2) starts at 0.030 + k*0.060
    for k in range(12):
        t = 10.0 + 0.030 * k
        slot = 1 if k % 2 == 0 else 2
        got = e._vote_slot(t, slot)
        assert got == slot
    t = 10.0 + 0.030 * 12                     # a TS1 burst whose CACH read as TS2
    assert e._vote_slot(t, 2) == 1
    assert e._vote_slot(t + 0.030, 2) == 2    # the next one is fine
    assert e._vote_slot(20.0, 2) == 2         # a new downlink later: votes start again


def test_dmr_repeater_head_start_keeps_the_burst_timing(cfg, monkeypatch):
    """K5WH v0.18.8: overs answered 100-160 ms late with no head start lost the repeater.
    A head start puts our samples ahead of the radio's packets; the bursts must still play
    at the same moment (the radio plays our samples in order, one per sample)."""
    import numpy as np
    import flexdv.modes.dmr as M
    res = []
    for lead in (0, 38):
        T = [100.0]
        monkeypatch.setattr(M.time, "monotonic", lambda: T[0])
        cfg.update({"station": {"dmr_id": 3106001},
                    "dmr": {"rf": {"access": "repeater", "timeslot": 2, "tx_timing_ms": 15.0}}})
        e, _ = _rpt_engine(cfg)
        e._t_ref, e._t_ref_seen = 99.95, 99.95
        e._rxlog.append((99.95, 0))
        e.transmitting = True
        e.on_tx_start()
        for j in range(40):
            T[0] = 100.0 + j * 128 / 24000
            e.tx_packet(np.zeros(128, np.float32))
            if j == 0 and lead:
                e.in_lead = True
                for _ in range(lead):
                    e.tx_packet(np.zeros(128, np.float32))
                e.in_lead = False
        st = e._tdma
        # when the first burst plays: radio started playing our sample 0 at 100.0
        res.append(100.0 + st["sched"][0] - st["b0"])
    d = (res[1] - res[0]) % 0.060                    # same 60 ms grid (the first burst may be later)
    assert min(d, 0.060 - d) < 2 / 24000


def test_filter_sweep_trusts_an_accepted_filt_command(cfg, caplog):
    """K5WH v0.18.11: the radio took 'filt 0 200 10000' without sending a filter status back;
    FlexDV's stored 300..3000 made its own 3 s check 'fix' the filter four times a minute."""
    import logging
    from flexdv.modes.dmr import DmrEngine

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeDmrAmbe()
        wf = Waveform(ctx, [DmrEngine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=DMR tx=1 client_handle=0x1A2B3C4D RF_frequency=436.888000 in_use=1 "
                     "filter_lo=300 filter_hi=3000")
        await asyncio.sleep(0.5)                  # FlexDV opens the filter; no status comes back
        n0 = radio.commands.count("filt 0 200 10000")
        await asyncio.sleep(7.0)                  # two sweeps
        await wf.stop()
        return radio.commands.count("filt 0 200 10000") - n0
    with caplog.at_level(logging.INFO):
        extra = asyncio.run(go())
    assert extra == 0 and "was changed to 300..3000" not in caplog.text


def test_backup_and_restore_every_setting(cfg, tmp_path):
    """K5WH: back up all settings and put them back on a rebuilt Pi in one step."""
    from flexdv.web.server import WebServer
    from flexdv.main import App
    from flexdv.config import Config
    import json as _json
    cfg.update({"station": {"callsign": "K5WH", "dmr_id": 3214094},
                "dmr": {"network": {"password": "s3cret"}, "rf": {"tx_timing_ms": 15.0}},
                "ysf": {"mic_gain_db": -20.0}})
    app = App(cfg)
    out = {}

    async def call(method, path, body=b""):
        r, w = await asyncio.open_connection("127.0.0.1", out["port"])
        w.write(f"{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
        await w.drain()
        head, _, data = (await r.read()).partition(b"\r\n\r\n")
        return head, data

    async def go():
        ws = WebServer(app, host="127.0.0.1", port=0)
        await ws.start()
        out["port"] = ws._srv.sockets[0].getsockname()[1]
        out["head"], out["backup"] = await call("GET", "/api/backup")
        # the Pi dies; a fresh FlexDV with defaults gets the file
        fresh = Config(tmp_path / "fresh" / "config.json")
        (tmp_path / "fresh").mkdir()
        app2 = App(fresh)
        ws2 = WebServer(app2, host="127.0.0.1", port=0)
        await ws2.start()
        out["port"] = ws2._srv.sockets[0].getsockname()[1]
        out["bad"] = await call("POST", "/api/restore", b'{"hello": 1}')
        out["ok"] = await call("POST", "/api/restore", out["backup"])
        out["fresh"] = fresh
        ws._srv.close(); ws2._srv.close()
    asyncio.run(go())
    assert b"attachment; filename=flexdv-backup-" in out["head"]
    b = _json.loads(out["backup"])
    assert b["flexdv_backup"] == 1 and b["config"]["dmr"]["network"]["password"] == "s3cret"
    assert b" 400 " in out["bad"][0]
    assert b" 200 " in out["ok"][0]
    f = out["fresh"]
    assert f.get("station", "callsign") == "K5WH" and f.get("dmr", "network", "password") == "s3cret"
    assert f.get("dmr", "rf", "tx_timing_ms") == 15.0 and f.get("ysf", "mic_gain_db") == -20.0
    assert _json.loads(f.path.read_text())["station"]["dmr_id"] == 3214094      # saved to disk


def test_heard_log_keeps_stations_heard_between_saves(tmp_path):
    from flexdv.heardlog import HeardLog
    import time as _t
    h = HeardLog(None, tmp_path / "h.json")
    h.heard("DMR", "3214094", "TG 1")
    h.heard("YSF", "K5WH", "DG-ID 0")         # within 5 s of the first save
    h._saved -= 6                             # time passes; the page asks for the list
    h.describe()
    assert len(HeardLog(None, tmp_path / "h.json").entries) == 2


def test_heard_list_logs_our_own_overs(cfg):
    """K5WH: own transmissions in the heard list, marked TX, timed until unkey."""
    import time as _t
    from flexdv.heardlog import HeardLog
    from flexdv.modes.p25 import P25Engine
    cfg.update({"station": {"callsign": "K5WH", "dmr_id": 3214094}})
    ctx = WaveformContext(cfg)
    ctx.heard = HeardLog(None)
    eng = P25Engine(ctx)
    eng.start_tx()
    _t.sleep(0.3)
    eng.end_tx()
    ctx.heard.heard("P25", "3114218", "TG 10200")         # someone answers
    log_ = ctx.heard.describe()["log"]
    tx = [e for e in log_ if e.get("tx")]
    assert len(tx) == 1 and tx[0]["via"] == "TX RF" and tx[0]["src"] == "3214094"
    assert tx[0]["dst"].startswith("TG ") and tx[0]["seconds"] >= 0.2 and not tx[0]["now"]
    assert log_[0]["src"] == "3114218" and not log_[0].get("tx")     # newest first, answer separate


def test_tx_filter_comes_back_after_a_restart_mid_mode(cfg, tmp_path):
    """K5WH: the TX filter stayed at 100..10000 Hz on HF.  FlexDV had restarted while a
    FlexDV mode was selected and then took its own wide filter for 'what it was'."""
    from flexdv.modes.dmr import DmrEngine

    async def session(radio_filter, leave=True, wait_start=0.2):
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeDmrAmbe()
        wf = Waveform(ctx, [DmrEngine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status(f"transmit lo={radio_filter[0]} hi={radio_filter[1]} rfpower=50")
        radio.status("slice 0 mode=DMR tx=1 client_handle=0x1A2B3C4D RF_frequency=444.45 in_use=1")
        await asyncio.sleep(0.3)
        if leave:
            radio.status("slice 0 mode=USB tx=1 client_handle=0x1A2B3C4D RF_frequency=14.2 in_use=1")
            await asyncio.sleep(0.3)
        cmds = list(radio.commands)
        wf.api = None if not leave else wf.api        # a crash: nothing put back
        if leave:
            await wf.stop()
        return cmds

    # 1: SSB filter 150..2850; DMR opens it; FlexDV dies before leaving the mode
    asyncio.run(session(("150", "2850"), leave=False))
    assert cfg.get("radio", "held_txfilter") == "150,2850"
    # 2: after the restart the radio still reports FlexDV's wide filter; leaving restores 150..2850
    cmds = asyncio.run(session(("100", "10000")))
    assert "transmit set filter_low=150 filter_high=2850" in cmds and cfg.get("radio", "held_txfilter") == ""
    # 3: the radio reports FlexDV's own filter and nothing is held: the HF values from the page
    cmds = asyncio.run(session(("100", "10000")))
    assert "transmit set filter_low=100 filter_high=2900" in cmds
    # 4: "always the values here"
    cfg.update({"radio": {"txfilter_restore": "fixed", "txfilter_restore_lo": 200, "txfilter_restore_hi": 2700}})
    cmds = asyncio.run(session(("150", "2850")))
    assert "transmit set filter_low=200 filter_high=2700" in cmds


def test_held_tx_filter_restored_at_start_up_when_not_in_a_flexdv_mode(cfg):
    from flexdv.modes.dmr import DmrEngine
    cfg.update({"radio": {"held_txfilter": "150,2850"}})

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        ctx.ambe = _FakeDmrAmbe()
        wf = Waveform(ctx, [DmrEngine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=USB tx=1 client_handle=0x1A2B3C4D RF_frequency=14.2 in_use=1")
        await asyncio.sleep(3.4)
        await wf.stop()
        return radio.commands
    cmds = asyncio.run(go())
    assert "transmit set filter_low=150 filter_high=2850" in cmds and cfg.get("radio", "held_txfilter") == ""


def test_dstar_repeater_list_starts_with_the_repeater_already_set(tmp_path):
    """K5WH: a list of D-STAR repeaters on the page; an existing RPT1/RPT2 starts it."""
    import json as _json
    from flexdv.config import Config, validate
    p = tmp_path / "config.json"
    p.write_text(_json.dumps({"dstar": {"rf": {"rpt1": "W5HN   B", "rpt2": "W5HN   G"}}}))
    c = Config(p)
    assert c.get("dstar", "rf", "repeaters") == [{"rpt1": "W5HN   B", "rpt2": "W5HN   G"}]
    assert not validate({"dstar": {"rf": {"repeaters": [{"rpt1": "K5WH   C", "rpt2": "K5WH   G"}]}}})
    assert validate({"dstar": {"rf": {"repeaters": [{"rpt1": "TOOLONGCALL", "rpt2": ""}]}}})
    assert validate({"dstar": {"rf": {"repeaters": "W5HN"}}})


def test_lists_saved_from_parallel_downloads(tmp_path, caplog):
    """In the radio's container every list downloaded at once and most saves failed
    ('flexdv-lists.tmp -> flexdv-lists.json: No such file'): the threads shared one
    temp file. Saves now take turns and the cache ends up holding every list."""
    import json
    from flexdv.net.lists import Lists
    p = tmp_path / "flexdv-lists.json"
    gate = threading.Barrier(4)

    def text(u):
        gate.wait(timeout=5)
        return "M17-138\t103.195.7.20\t17000\nYSF001\t1.2.3.4\t42000\n"
    L = Lists(p, fetch=lambda u: {}, autostart=False, fetch_text=text)
    keys = ["m17_hosts"] * 4               # same list four times: every one saves
    import flexdv.net.lists as lm
    real_write = lm.Path.write_text

    def slow_write(self, *a, **k):          # widen the window the race needed
        r = real_write(self, *a, **k)
        time.sleep(0.02)
        return r
    lm.Path.write_text = slow_write
    try:
        ts = [threading.Thread(target=L.refresh, args=(k,)) for k in keys]
        [t.start() for t in ts]
        [t.join(10) for t in ts]
    finally:
        lm.Path.write_text = real_write
    assert "could not save the list cache" not in caplog.text
    saved = json.loads(p.read_text())
    assert saved["m17_hosts"]["items"]


def test_config_folder_made_when_the_volume_is_missing(tmp_path, monkeypatch):
    """The radio started the container without /data: settings must still save."""
    from flexdv.config import default_path
    target = tmp_path / "data" / "flexdv.json"
    monkeypatch.setenv("FLEXDV_CONFIG", str(target))
    assert default_path() == target and target.parent.is_dir()
    blocked = tmp_path / "file"
    blocked.write_text("x")                 # a parent that can't be a folder
    monkeypatch.setenv("FLEXDV_CONFIG", str(blocked / "flexdv.json"))
    p = default_path()
    assert p.name == "flexdv.json" and p.parent != blocked and p.parent.is_dir()


def test_usb_report_says_what_the_host_sees(monkeypatch):
    import glob as g
    from flexdv.ambe import dv3000 as d
    monkeypatch.setattr(d.glob, "glob", lambda pat: [])
    r = d.usb_report()
    assert "Serial ports: none" in r


def test_dstar_can_register_under_another_mode_name(cfg):
    """K5WH: programs other than SmartSDR list DSTR but won't select it. With the
    name changed, the radio's mode list says DSTA and a slice set to DSTA runs D-STAR."""
    from flexdv.modes.dstar import DstarEngine
    cfg.update({"radio": {"dstar_mode_name": "DSTA"}})

    async def go():
        radio = MockRadio()
        await radio.start()
        ctx = WaveformContext(cfg)
        eng = DstarEngine(ctx)
        wf = Waveform(ctx, [eng], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=DSTA tx=1 client_handle=0x1A2B3C4D RF_frequency=444.450000 pan=0x40000000 in_use=1")
        await asyncio.sleep(1.0)
        state = (wf.active_mode, wf.active_slice, wf.slices[0].mode)
        await wf.stop()
        return radio.commands, state
    cmds, (mode, sl, smode) = asyncio.run(go())
    assert any(c.startswith("waveform create name=FlexDV-DSTR mode=DSTA ") or
               (c.startswith("waveform create") and " mode=DSTA " in c) for c in cmds)
    assert mode == "DSTR" and sl == 0 and smode == "DSTR"


def test_dstar_mode_name_is_checked():
    from flexdv.config import _validate
    assert not _validate({"radio": {"dstar_mode_name": "DSTA"}})
    assert not _validate({"radio": {"dstar_mode_name": "dsta"}})       # made upper case
    for bad in ("D-ST", "DSTARX", "D", "DMR", "FM"):
        assert _validate({"radio": {"dstar_mode_name": bad}}), bad


def test_dstar_is_dtr_on_the_radio_and_old_dstr_setting_moves(tmp_path, cfg):
    """v0.18.24: D-STAR registers as DTR by default; a v0.18.23 config that saved the
    then-default DSTR moves to DTR once, and a name chosen afterwards is kept."""
    import json
    async def go():
        radio = MockRadio()
        await radio.start()
        from flexdv.modes.dstar import DstarEngine
        ctx = WaveformContext(cfg)
        wf = Waveform(ctx, [DstarEngine(ctx)], "127.0.0.1", api_port=radio.port, vita_port=radio.vita_port)
        await wf.start()
        radio.status("slice 0 mode=DTR tx=1 client_handle=0x1A2B3C4D RF_frequency=444.450000 pan=0x40000000 in_use=1")
        await asyncio.sleep(1.0)
        mode = wf.active_mode
        await wf.stop()
        return radio.commands, mode
    cmds, mode = asyncio.run(go())
    assert any(c.startswith("waveform create") and " mode=DTR " in c for c in cmds) and mode == "DSTR"
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"config_version": 2, "radio": {"dstar_mode_name": "DSTR"}}))
    c = Config(p); c.load()
    assert c.get("radio", "dstar_mode_name") == "DTR" and json.loads(p.read_text())["config_version"] == 3
    p.write_text(json.dumps({"config_version": 3, "radio": {"dstar_mode_name": "DSTR"}}))
    c = Config(p); c.load()
    assert c.get("radio", "dstar_mode_name") == "DSTR"
