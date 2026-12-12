# FlexDV Quick Start

Get DMR, D-STAR, Fusion, NXDN, P25 and M17 on your FlexRadio in about 15 to 20 minutes.
FlexDV runs on a Raspberry Pi next to the radio and adds the new modes to SmartSDR's
mode menu. It works with the FLEX-6000, FLEX-8000 and Aurora series.

## What you need

- **Raspberry Pi 4 (2 GB or more) or Pi 5**, its power supply, and a **microSD card**
  (16 GB or larger).
- An **Ethernet cable** from the Pi to the same network as the radio. Wi-Fi isn't
  recommended: late audio packets leave gaps in what you transmit.
- An **AMBE stick** (ThumbDV, DVMEGA DVstick 30 or another AMBE-3000 stick) for DMR,
  D-STAR, Fusion and NXDN. P25 and M17 don't need one. An AMBEserver elsewhere on your
  network also works.
- Your **callsign** and a **DMR ID** (free from [radioid.net](https://radioid.net)).
  For NXDN, a separate **NXDN ID**, also from radioid.net.
- For 2 m / 70 cm: a **transverter** (such as a Q5 Signal unit) set up as an XVTR in
  SmartSDR, if your radio doesn't cover those bands.

## Steps

1. **Write Raspberry Pi OS to the SD card.** On your PC, install
   [Raspberry Pi Imager](https://www.raspberrypi.com/software/). Choose your Pi model and
   **Raspberry Pi OS (64-bit)**, the current release (Trixie). The Lite version without a
   desktop is fine.
2. **Customise it in Imager before writing** (Imager offers this after you click Next):
   - Hostname: `flexdv`
   - A username and password you'll remember
   - Your time zone
   - On the Services tab: **Enable SSH** (password login)

   Then write the card.
3. **Start the Pi.** Put the card in the Pi, connect Ethernet, plug the AMBE stick into a
   USB port, and power it on. Give it a couple of minutes the first time.
4. **Log in to the Pi.** Either:
   - With a keyboard and screen on the Pi: log in and open a **Terminal** window, or
   - From your PC: open a Command Prompt (Windows) or Terminal (Mac/Linux) and type
     `ssh yourusername@flexdv.local` (use the username from step 2). Answer `yes` to the
     first-time question, then enter your password.
5. **Bring the Pi up to date** (recommended):
   ```
   sudo apt update && sudo apt full-upgrade -y && sudo reboot
   ```
   Log in again after it restarts.
6. **Find your radio's IP address.** It's shown in SmartSDR's radio chooser when you
   connect, for example `192.168.1.50`.
7. **Install FlexDV.** Copy this command (GitHub shows a copy button at the right of the
   box):
   ```
   curl -fsSL https://raw.githubusercontent.com/K5WH-Walter/FlexDV/main/scripts/install-pi.sh | sudo bash -s -- 192.168.3.82
   ```
   Paste it into the Pi's terminal window (in most terminals: right-click, or
   Ctrl+Shift+V). **Change `192.168.3.82` at the end to your radio's IP address**,
   then press **Enter**. Enter your password if asked.

   The installer downloads FlexDV and builds the M17 and P25 voice libraries, which takes
   several minutes. It finishes with **`FlexDV is running.`**
8. **Check the radio.** In SmartSDR, open a slice's mode menu. The new modes appear next
   to the radio's own: **M17, DMR, DTR** (D-STAR), **YSF** (Fusion), **NXDN** and **P25**.
9. **Open FlexDV's settings page** in a web browser on your PC:
   `http://flexdv.local:8017/`. If that doesn't open, use the Pi's IP address instead:
   type `hostname -I` on the Pi to see it, and open `http://<that address>:8017/`.
10. **Fill in the settings, tab by tab.** Click **Save** at the bottom after changes.
    - **Station**: your callsign, DMR ID and location. Under *Modes shown in SmartSDR*,
      untick any modes you don't want in the menu.
    - **AMBE & Radio**: the header should show **AMBE:** with your stick's version. If
      not, click **Search for stick now**, or enter your AMBEserver's address. Also on
      this tab: the radio's IP, receive volume, and the HF TX filter FlexDV restores
      when you go back to an HF mode.
    - **Each mode tab (DMR, D-STAR, Fusion, NXDN, P25, M17)**: choose **RF (transverter)**
      to work radios, repeaters and hotspots over the air, or **Network (direct)** to
      connect FlexDV straight to the internet network.
      - For RF, set **Access**: *Simplex*, *Duplex (repeater)* with the
        **repeater offset** (for example +5000 kHz on 70 cm), or *Satellite split*.
        Then the mode's own settings: DMR colour code, timeslot and talkgroup; D-STAR
        RPT1, RPT2 and URCALL; Fusion DG-ID; NXDN ID, RAN and talkgroup; P25 ID, NAC
        and talkgroup; M17 CAN and destination.
      - For Network: DMR Brandmeister or TGIF server, hotspot password and talkgroup;
        D-STAR reflector and module; Fusion, NXDN, P25 and M17 reflector.
      - **Mic level**: start at the default. If you sound loud or distorted, turn it
        down (Fusion sounds best around −20 dB).
    - **Status** and **Heard** show what's happening and the stations heard, your own
      transmissions included (marked TX).
    - **Diagnostics** has the log. Check it if something doesn't work.
11. **Make your first contact.** In SmartSDR, tune to the frequency, pick the mode in the
    slice's mode menu, and key up. Watch the Status tab and the log.
12. **Back up your settings.** On **Diagnostics → Backup and restore**, click Backup and
    keep the file somewhere safe. It restores everything onto a new Pi in one step. It
    contains your network passwords, so keep it private.

## Later

- **Update FlexDV:** run the same install command from step 7 again. Your settings are
  kept.
- **See the log on the Pi:** `journalctl -u flexdv -f` (Ctrl+C to stop).
- **Restart FlexDV:** `sudo systemctl restart flexdv`
- FlexDV starts by itself whenever the Pi boots. The Pi can stay on with the radio.

## Help

- Full documentation: the [README](../README.md)
- Live help, 7 days a week: K5WH's Zoom support room at
  [www.k5wh.net/zoom](http://www.k5wh.net/zoom)
- Problems and suggestions: [GitHub Issues](https://github.com/K5WH-Walter/FlexDV/issues)
