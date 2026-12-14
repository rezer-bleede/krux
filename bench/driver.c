// Shared timing driver. Linked against one kernel implementation at a time.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N (1 << 20)
#define DOT_N (1 << 22)

float dot(const float *, const float *, int64_t);
void matmul(const float *, const float *, float *);
void prefix(const float *, float *, int64_t);
void stencil(const float *, float *, int64_t);
void histogram(const uint8_t *, uint32_t *, int64_t);
int64_t argmax(const float *, int64_t);
void conv(const float *, const float *, float *);

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t seed = 12345;
static uint32_t rnd(void) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(seed >> 32);
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *kernel = argv[1];
    int reps = atoi(argv[2]);
    void *pa = NULL, *pb = NULL, *pc = NULL;
    posix_memalign(&pa, 64, (size_t)DOT_N * 4);
    posix_memalign(&pb, 64, (size_t)DOT_N * 4);
    posix_memalign(&pc, 64, (size_t)DOT_N * 64);
    float *a = pa, *b = pb, *c = pc;
    for (int i = 0; i < DOT_N; i++) { a[i] = (float)(rnd() % 1000) / 1000.0f; b[i] = (float)(rnd() % 1000) / 1000.0f; }
    double checksum = 0;

    if (!strcmp(kernel, "dot")) {
        volatile float sink = 0;
        for (int r = 0; r < 3; r++) sink = dot(a, b, DOT_N);
        double t0 = now();
        for (int r = 0; r < reps; r++) sink = dot(a, b, DOT_N);
        double t1 = now();
        checksum = sink;
        printf("%.3f %.9g\n", (t1 - t0) * 1e9 / reps, checksum);
    } else if (!strcmp(kernel, "matmul")) {
        for (int r = 0; r < 3; r++) matmul(a, b, c);
        double t0 = now();
        for (int r = 0; r < reps; r++) matmul(a, b, c);
        double t1 = now();
        for (int i = 0; i < 128 * 128; i++) checksum += c[i];
        printf("%.3f %.9g\n", (t1 - t0) * 1e9 / reps, checksum);
    } else if (!strcmp(kernel, "prefix") || !strcmp(kernel, "stencil")) {
        float *out = c;
        for (int r = 0; r < 3; r++) {
            if (kernel[0] == 'p') prefix(a, out, N); else stencil(a, out, N);
        }
        double t0 = now();
        for (int r = 0; r < reps; r++) {
            if (kernel[0] == 'p') prefix(a, out, N); else stencil(a, out, N);
        }
        double t1 = now();
        for (int i = 0; i < N; i += 97) checksum += out[i];
        printf("%.3f %.9g\n", (t1 - t0) * 1e9 / reps, checksum);
    } else if (!strcmp(kernel, "conv")) {
        conv(a, b, c);
        double t0 = now();
        for (int r = 0; r < reps; r++) conv(a, b, c);
        double t1 = now();
        for (int i = 0; i < 64 * 64 * 64; i++) checksum += c[i];
        printf("%.3f %.9g\n", (t1 - t0) * 1e9 / reps, checksum);
    } else if (!strcmp(kernel, "argmax")) {
        volatile int64_t sink = 0;
        for (int r = 0; r < 3; r++) sink = argmax(a, DOT_N);
        double t0 = now();
        for (int r = 0; r < reps; r++) sink = argmax(a, DOT_N);
        double t1 = now();
        checksum = (double)sink;
        printf("%.3f %.9g\n", (t1 - t0) * 1e9 / reps, checksum);
    } else if (!strcmp(kernel, "histogram")) {
        uint8_t *data = (uint8_t *)a;
        for (int i = 0; i < DOT_N; i++) data[i] = (uint8_t)(rnd() & 255);
        uint32_t hist[256];
        memset(hist, 0, sizeof(hist));
        for (int r = 0; r < 3; r++) histogram(data, hist, DOT_N);
        double t0 = now();
        for (int r = 0; r < reps; r++) histogram(data, hist, DOT_N);
        double t1 = now();
        for (int i = 0; i < 256; i++) checksum += hist[i];
        printf("%.3f %.9g\n", (t1 - t0) * 1e9 / reps, checksum);
    } else {
        return 2;
    }
    free(pa); free(pb); free(pc);
    return 0;
}
