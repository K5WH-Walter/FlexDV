# FlexDV: multi-mode digital voice waveform for FlexRadio

FlexDV adds **DMR, D-STAR, System Fusion (YSF), NXDN, P25 and M17** as SmartSDR modes on
FLEX-8000 and Aurora radios. It's built for VHF/UHF through transverters such as the
Q5 Signal units. You talk on the Flex's own mic and listen on its own speaker. There
is no PC sound card or DAX in the path.

Each mode works one of two ways, chosen on the configuration page:

| Operation | What happens |
|---|---|
| **RF (transverter)** | The Flex works as a digital radio. Voice goes through the Q5 transverter to repeaters and hotspots. The talkgroup, URCALL, DG-ID or M17 destination you pick goes in every transmission. |
| **Network (direct)** | The Flex logs into Brandmeister or a reflector over the internet. RF power is held at 0 W while you talk. |

A **web configuration page** at `http://<radio-or-pi-ip>:8017/` sets:
- DMR talkgroups, Brandmeister master, and hotspot security password
- D-STAR repeater, URCALL, reflectors, and modules
- YSF, NXDN and P25 reflectors
- M17 reflectors and modules
- AMBE stick location, levels, and polarity

![FlexDV modes in SmartSDR's mode menu: M17, DMR, DSTR, YSF, NXDN and P25](docs/images/flexdv-mode-options.png)

*The FlexDV modes in SmartSDR's mode menu, alongside the radio's own modes. Here D-STAR
is selected on 444.450 MHz through a UHF transverter.*

## Status of this build

Every mode works on RF and on the network, tested on the air by K5WH with a FLEX-8600,
a Q5 UHF transverter and an MMDVM repeater (444.450 MHz, +5 MHz).

| Mode | RF (simplex / repeater) | Network | Vocoder |
|---|---|---|---|
| **DMR** | ✅ | ✅ TGIF¹ | AMBE+2 on DVSI stick |
| **D-STAR** | ✅ | ✅ XRF/XLX reflectors (DExtra) | AMBE on DVSI stick |
| **System Fusion (YSF)** | ✅ DN² | ✅ YSF reflectors | AMBE+2 on DVSI stick (DN) |
| **NXDN** | ✅ | ✅ NXDN reflectors | AMBE+2 on DVSI stick |
| **P25 Phase 1** | ✅ | ✅ P25 reflectors | IMBE in software (no stick) |
| **M17** | ✅ | ✅ M17 reflectors | Codec 2 3200 in software (no stick) |

¹ DMR through a repeater uses the repeater's timeslot timing. FlexDV wakes the repeater
and keys again by itself; set **TX timing** on the DMR page once (15 ms on K5WH's repeater).
Brandmeister doesn't accept FlexDV's login: its rules keep that connection for hotspots
and repeaters, so use TGIF (or a hotspot on RF).
² Fusion VW (full-rate IMBE) can be chosen but is experimental: repeaters relay it, but
radios have not played its audio yet. Use DN.

**Satellite split** (two slices, uplink and downlink, receive while transmitting) is
offered in every mode; D-STAR has been used on the air this way.

The software is also covered by a test suite (160+ tests): the radio side (waveform
registration, slices, PTT, VITA-49 audio), every mode's framing against reference
implementations, the DVSI driver, the network clients and the configuration page.

## How the radio side works (v0.2.0)

Measurements on a FLEX-8000 (and M0LTE's on a FLEX-6500) showed:
- Waveform streams are **complex I/Q at 24 kSPS**, not stereo audio.
- The radio transmits only the negative half of the waveform's baseband. On a DIGU
  waveform, it lands at slice + f.
- The waveform's `tx_filter` has no effect. The radio's **global transmit filter**
  (default about 3 kHz) sets the transmit width, up to about 10 kHz.

So FlexDV registers its modes on **DIGU** and does the FM itself. Each signal
is generated as complex FM at -5 kHz and demodulated in software. While a FlexDV mode is
selected, the transmit filter opens to 100-10000 Hz, then goes back to your setting.

**The dial shows the channel (v0.3.5).** Because only one side reaches the air,
the signal is generated 5 kHz above the transmit carrier. While a FlexDV mode is
selected, FlexDV sets the slice's **XIT and RIT to -5 kHz**, so transmit and
receive both happen exactly on the dial frequency. Your own XIT/RIT come back when
you leave the mode.

**Receive on the Pi uses the waveform stream (v0.3.6).** Delivered over the network
to a Pi, the waveform receive stream decodes M17. DAX IQ stays available as an
experimental option, but on the FLEX-8000 the radio created the stream and sent no
data. Background from earlier versions: Raw packet captures showed the waveform *receive*
stream delivers only 16 usable I/Q samples per 128-sample packet. That's enough for
narrow voice modes, not for 9 kHz FM data modes. So FlexDV receives through DAX IQ,
the way FlexRadio's own DAX program does:
- **In SmartSDR, set DAX IQ channel 4** (configurable) on the panadapter that shows
  your digital slice.
- FlexDV opens the stream for that channel, shifts the channel offset from the
  panadapter centre, and demodulates FM in software. It never creates panadapters,
  slices or GUI clients.
- Keep the slice near the panadapter centre: within ±20 kHz at 48 kS/s, ±80 kHz at
  192 kS/s.
- DAX IQ can't reach a waveform running *inside* the radio. Use the Raspberry Pi
  install for receive.

## Install on a FLEX-8000 / Aurora

1. Download `flexdv-waveform-<version>.tar.gz` from Releases. **Don't unzip it.**
2. In SmartSDR, open **Tools → Waveforms → Docker → Install** and choose the file.
3. M17, DMR, DSTR, YSF and NXDN appear as slice modes.
4. Open `http://<radio-ip>:8017/` and fill in your callsign, DMR ID and reflectors.
5. Plug the DVSI stick into the radio's USB port. Or run AMBEserver on a PC/Pi and
   enter its address on the **AMBE & Radio** tab.

Transverter: set up the Q5 as an XVTR in SmartSDR as usual. FlexDV sees the real
VHF/UHF frequency.

### Run on a Raspberry Pi (recommended for receive on the FLEX-8000)

A waveform running *inside* the radio gets a receive stream too narrow for 9 kHz
modes, and the radio can't send it DAX IQ. On a Pi on the same LAN, receive goes
through DAX IQ and transmit through the waveform. FreeDV supports FLEX-6000 radios
the same way.

1. **Recommended hardware: Raspberry Pi 4 with 2 GB or more** (a Pi 5 works too), with
   **Raspberry Pi OS 64-bit (Bookworm or later)**, on wired Ethernet to the same network
   as the radio. A Pi 3B should manage one mode at a time, with less headroom (P25 voice
   and M17's Codec2 run in software on the Pi); Wi-Fi is not recommended, as late audio
   packets leave gaps in what you transmit.
2. In SmartSDR, **uninstall the FlexDV waveform from the radio** (Tools → Waveforms),
   so only one copy registers the modes.
3. On the Pi, with your radio's IP address:
   ```
   curl -fsSL https://raw.githubusercontent.com/K5WH-Walter/FlexDV/main/scripts/install-pi.sh | sudo bash -s -- 192.168.3.82
   ```
4. Open the configuration page at `http://<pi-address>:8017/`. FlexDV starts at boot.
   Log: `journalctl -u flexdv -f`. Update: run the same command again.

### AMBE stick plugged into the radio (FlexDV on the Pi)

D-STAR, DMR, Fusion and NXDN need the DVSI stick for every voice frame. If the stick
is in the radio's USB port while FlexDV runs on the Pi:

1. Install the FlexDV waveform package in the radio as well (SmartSDR → Waveforms).
   Inside the radio it starts as an **AMBE relay only**: it registers no modes, so it
   doesn't clash with the Pi. Its page at `http://<radio-ip>:8017/` shows "AMBE relay".
2. On the Pi's page, AMBE vocoder: set **Network host** to the radio's IP address.
   FlexDV tries the AMBEserver port (UDP 2460) first, then a tunnel over port 8017.
3. Press **Search for stick now**. The header should show `AMBE: FlexDV relay ...`.

If the radio doesn't let the container see the USB stick, plug the stick into the Pi
instead. It's found automatically.

### Docker on a Pi or PC (alternative)

```
docker load < flexdv-waveform-<version>.tar.gz     # or build: docker build -t flexdv-waveform .
SSDR_RADIO_ADDRESS=192.168.1.20 scripts/run-on-pi.sh
```

## Things to confirm on a real radio

These can't be proven without hardware or FlexRadio's input:

1. **`underlying_mode=DFM`**. The FlexRadio ThumbDV D-STAR waveform used this flat
   FM-discriminator mode, and the modems depend on it. Confirm that 8000/Aurora
   firmware still offers it. If not, the fallback is to run over DIGU and FM-demodulate in software.
2. **USB passthrough into the waveform container.** Can the container see `/dev/ttyUSB*`
   when the stick is in the radio? It worked for the old 6000-series waveform. Until
   FlexRadio confirms it for Docker waveforms, use AMBEserver on the LAN. Auto mode
   falls back to it by itself.
3. **Container networking and storage.** Port 8017 must be reachable on the radio's IP,
   and `/data` must survive a reboot. If `/data` isn't writable, settings fall back to the home folder.
4. **Several waveforms from one client.** The FreeDV developers saw the radio
   misbehave when one client removed several waveforms. FlexDV registers five, and
   on shutdown removes only the first, like freedv-flex does.
5. **Deviation and polarity.** Set the TX level for about 2.4 kHz peak deviation on
   M17, using a service monitor or another M17 radio. Use the invert switches if
   stations can't decode you, or you can't decode them.

## Phase 2: the AMBE-mode air interfaces

These slot into `flexdv/modes/ambe_modes.py`. Each fills in `send_ambe()` (frame and
modulate) and `demodulate()`. The modem pieces in `modes/fsk4.py` already handle
sync search, gain and offset tracking, and pulse shaping at a whole number of samples per symbol.

- **D-STAR**: done for RF (v0.4.0). `modes/dstarlib.py` (header FEC, interleave and
  scramble tables from MMDVM, verified bit-exact against MMDVM's own encoder),
  `modes/gmsk.py` (GMSK BT 0.35 modem and sync-tracking receiver with late entry),
  `modes/dstar.py` (engine). Network: DExtra (XRF/XLX) receive and transmit.
- **DMR**: done for RF simplex / direct mode (v0.7.0). `modes/dmrlib.py` (slot type Golay(20,8),
  full LC with BPTC(196,96) and RS(12,9), EMB QR(16,7), embedded LC; byte-for-byte against
  compiled MMDVMHost), `modes/dmr.py` (MS-sourced bursts with MMDVM's DMO fill on transmit;
  sync search plus a 60 ms burst flywheel on receive, late entry from the embedded LC).
- **DMR repeaters and duplex hotspots** (v0.9.0): receive follows the BS-sourced downlink
  (CACH slot bit, one chosen timeslot); transmit sends MS bursts only in our slot, timed from
  the downlink, with RF off in the other slot. A quiet repeater is woken with a BS_Dwn_Act
  CSBK. \*The Flex's transmit timing correction is found automatically: after each
  transmission FlexDV checks the repeater's hang-time LC for its own ID and steps the
  correction until it is repeated (simulated; to be confirmed on air).
- **DMR networks** (v0.8.0): Brandmeister and TGIF over the MMDVM "Homebrew" protocol, transmit
  and receive. Server and talkgroup pulldowns come from each network's published list
  (`net/lists.py`), cached on disk, with a built-in copy for when there is no internet.
- **YSF**: done for RF DN mode (v0.5.0). `modes/ysflib.py` (FICH, CSD, DCH and VCH, verified
  byte-for-byte against compiled MMDVM_CM YSF2DMR code), `modes/ysf.py` (C4FM RRC 0.2 engine).
  Network: YSF reflectors, receive and transmit. VW (Voice Wide, IMBE full rate) transmit and receive (v0.18.0).
- **NXDN**: done for RF 4800 / 6.25 kHz (v0.6.0). `modes/nxdnlib.py` (LICH, SACCH, FACCH1,
  VCH with Golay + PRNG, scrambler; checked byte-for-byte against compiled MMDVMHost),
  `modes/nxdn.py` (2400 sym/s, RRC 0.2 + MMDVM sinc). Network: NXDN reflectors, receive and transmit.
- **P25** Phase 1 (v0.17.0): `modes/p25lib.py` (sync, NID with BCH, status symbols, header
  with RS(36,20,17) + Golay(18,6,8), LDU1/LDU2 link control with RS(24,12,13)/(24,16,9) +
  Hamming(10,6,3), IMBE with Golay(23,12) + Hamming(15,11) + PRN; checked bit for bit
  against compiled MMDVMHost), `modes/p25.py` (C4FM 4800 sym/s, raised cosine 0.2, boxcar
  receive). Voice is the IMBE vocoder in software (`native/imbe`, Pavel Yazev's fixed-point
  implementation, GPL-3.0-or-later): AMBE-3000 sticks don't do P25 Phase 1 full rate.
  Network: P25 reflectors, receive and transmit.
- **D-STAR REF (DPlus) and DCS** network protocols.

- **Heard tab** (v0.10.0): every station received, in every mode, RF and network, with
  callsign, name and location from RadioID's user database (`userdb.py`, SQLite next to the
  config, about 320,000 DMR users; updates nightly at 03:00 or on demand, falls back to a daily GitHub
  mirror when radioid.net can't be reached).

- **Backup and restore** (v0.18.15): Diagnostics → *Download backup* saves every setting
  (hotspot passwords included: keep the file private) to a JSON file; *Restore from file* on
  a new or rebuilt Pi puts them all back and applies them. The settings replaced are kept as
  `config.before-restore.json` next to `config.json`.

- **Satellite split** (v0.11.0): two slices in the same FlexDV mode = downlink + uplink, e.g.
  D-STAR through SO-131 (145.925 up, 436.888 down). The TX slice is the uplink; FlexDV
  receives the downlink while transmitting (SmartSDR full duplex). The radio interleaves
  both slices' audio on one stream (a pair of packets per 5.3 ms block); FlexDV takes the
  pair apart and identifies the downlink by its wide filter (the uplink slice gets 100-2800 Hz).
  Every mode can do this (v0.18.14): choose **Access: Satellite split** on its page. DMR in
  split transmits like simplex (direct mode), not on a repeater's timing.

The reference sources for these are MMDVM, MMDVMHost and DroidStar (all GPL).

## Layout

```
flexdv/flex/      SmartSDR TCP API + VITA-49 audio
flexdv/waveform.py  mode registration, slice/PTT tracking, audio routing
flexdv/modes/     M17 (libm17 + Codec2), AMBE modes, 4FSK modem
flexdv/ambe/      DVSI AMBE-3000 driver (USB serial or AMBEserver UDP)
flexdv/net/       Brandmeister, M17, DExtra, YSF, NXDN, P25 network clients
native/imbe/      P25 IMBE vocoder (C++, built by the installer or on first use)
flexdv/web/       configuration page + JSON API
tests/            mock radio, fake AMBEserver/master/reflector, M17 loopback
```

## License

GPL-2.0-or-later. Links the M17 reference library (libm17, GPL-2.0-or-later),
libcodec2 (LGPL-2.1) and the P25 IMBE vocoder (native/imbe, GPL-3.0-or-later; the
combined program is therefore distributed under GPL-3.0-or-later). The radio-side protocol follows FlexRadio's published waveform
examples and the FreeDV FlexRadio integration.

73 de K5WH. Support on the 24/7 Zoom channel: http://www.k5wh.net/zoom
