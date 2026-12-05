# IMBE vocoder (P25 Phase 1 full rate)

Fixed-point IMBE encoder/decoder by Pavel Yazev (2009), GPL-3.0-or-later, as carried
in OP25 and DroidStar. FlexDV uses it for P25 voice because DVSI AMBE-3000 sticks
(ThumbDV, DV3000) do not do P25 Phase 1 full rate.

`imbe_c.cc` is FlexDV's small C interface for Python (ctypes). Build:

    g++ -O2 -fPIC -shared -w *.cc -o libimbe.so

The installer builds it into /opt/flexdv/lib; if it is missing FlexDV builds it
itself the first time P25 is used (needs g++).
