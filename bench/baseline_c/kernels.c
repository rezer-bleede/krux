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
