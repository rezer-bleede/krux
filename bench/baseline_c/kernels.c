#include <stdint.h>
#include <stddef.h>

// Pointer qualifiers mirror each kernel's declared aliasing fact in Krux.
// The loop sources are otherwise identical to bench/kernels/*.kx.

float dot(const float * restrict a, const float * restrict b, int64_t n) {
    float s = 0.0f;
    for (int64_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

void matmul(const float * restrict a, const float * restrict b, float * restrict c) {
    for (int64_t i = 0; i < 128; i++)
        for (int64_t j = 0; j < 128; j++) {
            float s = 0.0f;
            for (int64_t k = 0; k < 128; k++) s += a[k * 128 + i] * b[k * 128 + j];
            c[i * 128 + j] = s;
        }
}

void prefix(const float * restrict x, float * restrict out, int64_t n) {
    // Same declared reassociation license as (schedule (fastmath)) in prefix.kx.
#pragma clang fp reassociate(on)
    float s = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        float v = x[i];
        out[i] = s;
        s += v;
    }
}

void stencil(const float * restrict x, float * restrict y, int64_t n) {
    for (int64_t i = 1; i < n - 1; i++)
        y[i] = 0.33333334f * (x[i - 1] + x[i] + x[i + 1]);
}

void conv(const float * restrict inp, const float * restrict w, float * restrict out) {
    for (int64_t y = 0; y < 64; y++)
        for (int64_t x = 0; x < 64; x++)
            for (int64_t oc = 0; oc < 64; oc++) {
                float s = 0.0f;
                for (int64_t ky = 0; ky < 3; ky++)
                    for (int64_t kx = 0; kx < 3; kx++)
                        for (int64_t ic = 0; ic < 64; ic++)
                            s += inp[(((y + ky) * 66 + (x + kx)) * 64) + ic]
                               * w[(((ky * 3 + kx) * 64 + ic) * 64) + oc];
                out[((y * 64 + x) * 64) + oc] = s;
            }
}

int64_t argmax(const float * restrict a, int64_t n) {
    int64_t bi = 0;
    float bv = a[0];
    for (int64_t i = 1; i < n; i++) {
        if (a[i] > bv) { bv = a[i]; bi = i; }
    }
    return bi;
}

void histogram(const uint8_t * restrict data, uint32_t *hist, int64_t n) {
    for (int64_t i = 0; i < n; i++) hist[data[i]]++;
}
