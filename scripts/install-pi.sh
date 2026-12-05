#!/usr/bin/env bash
# FlexDV installer for Raspberry Pi 4/5 (recommended: Pi 4 with 2 GB or more; Raspberry Pi OS
# 64-bit, Bookworm or later)
# or any Debian/Ubuntu machine on the same LAN as the FlexRadio.
#
#   curl -fsSL https://raw.githubusercontent.com/K5WH-Walter/FlexDV/main/scripts/install-pi.sh | sudo bash -s -- 192.168.3.82
#
# The argument is the radio's IP address (optional: without it FlexDV finds the
# radio by its discovery broadcast).  Run the same command again to update.
set -euo pipefail

RADIO_IP="${1:-}"
REPO="https://github.com/K5WH-Walter/FlexDV.git"
LIBM17_REPO="https://github.com/M17-Project/libm17.git"
LIBM17_COMMIT="49c3010ab180108286178051be882947ecc14e74"
PREFIX=/opt/flexdv
DATA=/var/lib/flexdv
SVC=/etc/systemd/system/flexdv.service

if [ "$(id -u)" -ne 0 ]; then
    echo "Please run with sudo." >&2
    exit 1
fi

echo "== FlexDV installer =="
echo "-- installing packages"
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake build-essential \
    python3 python3-numpy python3-serial libcodec2-dev >/dev/null

echo "-- getting FlexDV"
if [ -d "$PREFIX/.git" ]; then
    git -C "$PREFIX" fetch -q --tags origin
    git -C "$PREFIX" reset -q --hard origin/main
else
    rm -rf "$PREFIX"
    git clone -q "$REPO" "$PREFIX"
fi
echo "   version $(grep -oP '"\K[^"]+' "$PREFIX/flexdv/__init__.py")"

echo "-- building the M17 library (libm17)"
if [ ! -f "$PREFIX/lib/libm17.so" ] || [ "$(cat "$PREFIX/lib/.commit" 2>/dev/null)" != "$LIBM17_COMMIT" ]; then
    tmp=$(mktemp -d)
    git clone -q "$LIBM17_REPO" "$tmp/libm17"
    git -C "$tmp/libm17" checkout -q "$LIBM17_COMMIT"
    if ! { cmake -S "$tmp/libm17" -B "$tmp/build" -DBUILD_STATIC_LIB=OFF -DBUILD_TESTING=OFF \
              -DCMAKE_BUILD_TYPE=Release && cmake --build "$tmp/build" -j"$(nproc)"; } >"$tmp/build.log" 2>&1; then
        echo "libm17 build failed:"; tail -30 "$tmp/build.log"; exit 1
    fi
    mkdir -p "$PREFIX/lib"
    cp -L "$tmp/build/libm17.so" "$PREFIX/lib/libm17.so"
    echo "$LIBM17_COMMIT" > "$PREFIX/lib/.commit"
    rm -rf "$tmp"
fi

echo "-- building the P25 IMBE vocoder (libimbe)"
mkdir -p "$PREFIX/lib"
if ! g++ -O2 -fPIC -shared -w "$PREFIX"/native/imbe/*.cc -o "$PREFIX/lib/libimbe.so.tmp" 2>/tmp/imbe-build.log; then
    echo "libimbe build failed (P25 voice will try again on first use):"; tail -20 /tmp/imbe-build.log
else
    mv "$PREFIX/lib/libimbe.so.tmp" "$PREFIX/lib/libimbe.so"
fi

echo "-- service account and settings folder"
id flexdv >/dev/null 2>&1 || useradd --system --home-dir "$DATA" --shell /usr/sbin/nologin flexdv
for g in dialout plugdev; do         # USB AMBE stick (/dev/ttyUSB*): dialout, or plugdev on some Pi images
    if getent group "$g" >/dev/null; then usermod -a -G "$g" flexdv; fi
done
# FTDI AMBE sticks (ThumbDV): 1 ms USB latency, or AMBE decoding can't keep real time
cat > /etc/udev/rules.d/99-flexdv-ftdi.rules <<'RULE'
ACTION=="add", SUBSYSTEM=="usb-serial", DRIVERS=="ftdi_sio", ATTR{latency_timer}="1"
RULE
udevadm control --reload-rules 2>/dev/null || true
for t in /sys/bus/usb-serial/devices/ttyUSB*/latency_timer; do [ -w "$t" ] && echo 1 > "$t"; done 2>/dev/null || true
mkdir -p "$DATA"
chown flexdv:flexdv "$DATA"
chmod 700 "$DATA"                     # holds the Brandmeister hotspot password

echo "-- systemd service"
cat > "$SVC" <<EOF
[Unit]
Description=FlexDV digital voice waveform for FlexRadio
After=network-online.target
Wants=network-online.target

[Service]
User=flexdv
Group=flexdv
WorkingDirectory=$PREFIX
Environment=PYTHONPATH=$PREFIX
Environment=LIBM17=$PREFIX/lib/libm17.so
Environment=LIBIMBE=$PREFIX/lib/libimbe.so
Environment=FLEXDV_CONFIG=$DATA/flexdv.json
Environment=PYTHONUNBUFFERED=1
Environment=SSDR_RADIO_ADDRESS=$RADIO_IP
ExecStart=/usr/bin/python3 -m flexdv
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable -q flexdv
systemctl restart flexdv

sleep 3
IP=$(hostname -I | awk '{print $1}')
echo
if systemctl is-active -q flexdv; then
    echo "FlexDV is running."
else
    echo "FlexDV did not start. Last log lines:"
    journalctl -u flexdv -n 20 --no-pager
    exit 1
fi
echo "  Configuration page:  http://$IP:8017/"
echo "  Live log:            journalctl -u flexdv -f"
echo "  Update later:        run this same command again"
echo
echo "Remember: uninstall the FlexDV waveform from the radio (SmartSDR > Tools > Waveforms)"
echo "so only this copy registers the modes."
