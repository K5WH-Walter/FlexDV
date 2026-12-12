# FlexDV waveform container for FLEX-8000 / Aurora (arm64).
# Also runs on a Raspberry Pi 4/5 or a PC with podman/docker (host networking).

ARG LIBM17_COMMIT=49c3010ab180108286178051be882947ecc14e74

FROM debian:bookworm-slim AS libm17
ARG LIBM17_COMMIT
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git cmake make gcc libc6-dev \
 && git clone https://github.com/M17-Project/libm17.git /src && cd /src && git checkout ${LIBM17_COMMIT} \
 && cmake -B build -DBUILD_STATIC_LIB=OFF -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release \
 && cmake --build build -j"$(nproc)" && cp -L build/libm17.so /libm17.so

FROM debian:bookworm-slim AS libimbe
RUN apt-get update && apt-get install -y --no-install-recommends g++ libc6-dev
COPY native/imbe /src
RUN g++ -O2 -fPIC -shared -w /src/*.cc -o /libimbe.so

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libcodec2-1.0 \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir "numpy>=1.26,<3" "pyserial>=3.5"
COPY --from=libm17 /libm17.so /usr/local/lib/libm17.so
COPY --from=libimbe /libimbe.so /usr/local/lib/libimbe.so
COPY flexdv /app/flexdv
RUN mkdir -p /data
ENV PYTHONPATH=/app LIBM17=/usr/local/lib/libm17.so LIBIMBE=/usr/local/lib/libimbe.so FLEXDV_CONFIG=/data/flexdv.json PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8017/tcp
EXPOSE 2460/udp

LABEL com.flexradio.waveform.name=flexdv
LABEL org.opencontainers.image.title="FlexDV" \
      org.opencontainers.image.description="DMR, D-STAR, YSF, NXDN, P25 and M17 waveform for FlexRadio" \
      org.opencontainers.image.licenses="GPL-2.0-or-later"

ENTRYPOINT ["python", "-m", "flexdv"]
