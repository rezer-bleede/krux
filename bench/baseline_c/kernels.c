#include <stdint.h>
#include <stddef.h>

float dot(const float *a, const float *b, int64_t n) {
    float s = 0.0f;
    for (int64_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

void matmul(const float *a, const float *b, float *c) {
    for (int64_t i = 0; i < 128; i++)
        for (int64_t j = 0; j < 128; j++) {
            float s = 0.0f;
            for (int64_t k = 0; k < 128; k++) s += a[k * 128 + i] * b[k * 128 + j];
            c[i * 128 + j] = s;
        }
}

void prefix(const float *x, float *out, int64_t n) {
    float s = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        float v = x[i];
        out[i] = s;
        s += v;
    }
}

void stencil(const float *x, float *y, int64_t n) {
    for (int64_t i = 1; i < n - 1; i++)
        y[i] = 0.33333334f * (x[i - 1] + x[i] + x[i + 1]);
}

void histogram(const uint8_t *data, uint32_t *hist, int64_t n) {
    for (int64_t i = 0; i < n; i++) hist[data[i]]++;
}
