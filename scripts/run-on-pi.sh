#!/bin/sh
# Run FlexDV on a Raspberry Pi 4/5 or Linux PC instead of inside the radio
# (FLEX-6000 owners, or 8000/Aurora owners who keep the AMBE stick on the Pi).
#   ./run-on-pi.sh                 auto-discover the radio
#   SSDR_RADIO_ADDRESS=192.168.1.20 ./run-on-pi.sh
set -e
IMAGE=${IMAGE:-flexdv-waveform}
DEV=""
for d in /dev/ttyUSB* /dev/ttyACM*; do [ -e "$d" ] && DEV="$DEV --device $d"; done
exec docker run --rm -it --network host -v flexdv-data:/data $DEV \
  -e SSDR_RADIO_ADDRESS="${SSDR_RADIO_ADDRESS:-}" "$IMAGE"
