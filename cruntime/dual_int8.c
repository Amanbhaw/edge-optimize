/* dual_int8.c — Step 2: Dual-Residual INT8 (~14-bit effective at 2 bytes/value) */
#include "pramana_core.h"
#include <math.h>
#include <string.h>
#include <stdio.h>

static inline int32_t round_f32(float v) {
    return (v >= 0.0f) ? (int32_t)(v + 0.5f) : (int32_t)(v - 0.5f);
}

static inline int8_t clamp_i8_127(int32_t v) {
    if (v < -127) return -127;
    if (v >  127) return  127;
    return (int8_t)v;
}

void quantize_dual(const float* x, int n, int8_t* q1, int8_t* q2, float* s1, float* s2) {
    float max_abs = 0.0f;
    for (int i = 0; i < n; ++i) {
        float a = fabsf(x[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0.0f) {
        *s1 = 1.0f;
        *s2 = 1.0f / 127.0f;
        memset(q1, 0, (size_t)n);
        memset(q2, 0, (size_t)n);
        return;
    }
    float scale1 = max_abs / 127.0f;
    float scale2 = scale1 / 127.0f;
    float inv_s1 = 1.0f / scale1;
    float inv_s2 = 1.0f / scale2;

    *s1 = scale1;
    *s2 = scale2;

    for (int i = 0; i < n; ++i) {
        int8_t v1 = clamp_i8_127(round_f32(x[i] * inv_s1));
        float rem = x[i] - ((float)v1 * scale1);
        int8_t v2 = clamp_i8_127(round_f32(rem * inv_s2));
        q1[i] = v1;
        q2[i] = v2;
    }
}

void quantize_dual_per_channel(
    const float* W, int O, int K,
    int8_t* q1, int8_t* q2, float* s1, float* s2
) {
    for (int o = 0; o < O; ++o) {
        size_t off = (size_t)o * (size_t)K;
        quantize_dual(W + off, K, q1 + off, q2 + off, &s1[o], &s2[o]);
    }
}

void dequant_dual(const int8_t* q1, const int8_t* q2, int n, float s1, float s2, float* out) {
    for (int i = 0; i < n; ++i) {
        out[i] = ((float)q1[i] * s1) + ((float)q2[i] * s2);
    }
}

void gemm_dual_int8(
    const int8_t* restrict A1, const int8_t* restrict A2,
    const int8_t* restrict B1_T, const int8_t* restrict B2_T,
    const float* restrict bias, float* restrict C_out,
    size_t M, size_t N, size_t K,
    float sa1, float sa2,
    const float* restrict sb1, const float* restrict sb2
) {
    for (size_t m = 0; m < M; ++m) {
        const int8_t* a1_row = A1 + (m * K);
        const int8_t* a2_row = A2 + (m * K);
        float* c_row = C_out + (m * N);

        for (size_t n = 0; n < N; ++n) {
            const int8_t* b1_row = B1_T + (n * K);
            const int8_t* b2_row = B2_T + (n * K);

            int32_t acc11 = 0, acc12 = 0, acc21 = 0, acc22 = 0;

            size_t k = 0;
            for (; k + 4 <= K; k += 4) {
                int32_t a1_0 = a1_row[k], a1_1 = a1_row[k+1], a1_2 = a1_row[k+2], a1_3 = a1_row[k+3];
                int32_t a2_0 = a2_row[k], a2_1 = a2_row[k+1], a2_2 = a2_row[k+2], a2_3 = a2_row[k+3];
                int32_t b1_0 = b1_row[k], b1_1 = b1_row[k+1], b1_2 = b1_row[k+2], b1_3 = b1_row[k+3];
                int32_t b2_0 = b2_row[k], b2_1 = b2_row[k+1], b2_2 = b2_row[k+2], b2_3 = b2_row[k+3];

                acc11 += a1_0 * b1_0 + a1_1 * b1_1 + a1_2 * b1_2 + a1_3 * b1_3;
                acc12 += a1_0 * b2_0 + a1_1 * b2_1 + a1_2 * b2_2 + a1_3 * b2_3;
                acc21 += a2_0 * b1_0 + a2_1 * b1_1 + a2_2 * b1_2 + a2_3 * b1_3;
                acc22 += a2_0 * b2_0 + a2_1 * b2_1 + a2_2 * b2_2 + a2_3 * b2_3;
            }
            for (; k < K; ++k) {
                int32_t a1 = a1_row[k], a2 = a2_row[k];
                int32_t b1 = b1_row[k], b2 = b2_row[k];
                acc11 += a1 * b1;
                acc12 += a1 * b2;
                acc21 += a2 * b1;
                acc22 += a2 * b2;
            }

            float w1 = sb1[n], w2 = sb2[n];
            float sum = ((float)acc11 * (sa1 * w1))
                      + ((float)acc12 * (sa1 * w2))
                      + ((float)acc21 * (sa2 * w1))
                      + ((float)acc22 * (sa2 * w2));
            if (bias != NULL) sum += bias[n];
            c_row[n] = sum;
        }
    }
}

int pramana_selftest_all(void) {
    const float test_vec[4] = { 1.27f, -0.635f, 0.0024f, -0.0008f };
    int8_t q1[4], q2[4];
    float s1 = 0.0f, s2 = 0.0f;
    quantize_dual(test_vec, 4, q1, q2, &s1, &s2);

    if (q1[0] != 127 || q1[2] != 0 || q2[2] != 30) {
        fprintf(stderr, "[FAIL] Dual-quant golden mismatch: q1[2]=%d, q2[2]=%d\n", q1[2], q2[2]);
        return 1;
    }

    uint64_t d1 = pramana_digest_bytes(q1, sizeof(q1));
    uint64_t d2 = pramana_digest_bytes(q2, sizeof(q2));
    if (d1 == 0 || d2 == 0) return 1;
    return 0;
}
