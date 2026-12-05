/*
 * C interface to the P25 IMBE vocoder (Pavel Yazev, GPL-3.0-or-later) for FlexDV's ctypes binding.
 * One vocoder object per direction: encode keeps its own analysis state, decode its synthesis state.
 */
#include "imbe_vocoder.h"

extern "C" {
void *imbe_new(void) { return new imbe_vocoder(); }
void imbe_free(void *v) { delete static_cast<imbe_vocoder *>(v); }
/* 160 samples of 8 kHz 16-bit audio -> 11 bytes (88 bits, the P25 network form) */
void imbe_encode(void *v, const int16_t *pcm, uint8_t *imbe11) {
    int16_t buf[160];
    memcpy(buf, pcm, sizeof(buf));
    static_cast<imbe_vocoder *>(v)->encode_4400(buf, imbe11);
}
/* 11 bytes -> 160 samples */
void imbe_decode(void *v, const uint8_t *imbe11, int16_t *pcm) {
    uint8_t buf[11];
    memcpy(buf, imbe11, sizeof(buf));
    static_cast<imbe_vocoder *>(v)->decode_4400(pcm, buf);
}
}
