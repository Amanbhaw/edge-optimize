/* quantize.c — Step 0: Deterministic INT8 Calibration, Quantization & Dequantization */
#include "pramana_core.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline int32_t round_ties_away_f32(float v) {
    return (v >= 0.0f) ? (int32_t)(v + 0.5f) : (int32_t)(v - 0.5f);
}

static inline int8_t clamp_i8_sym(int32_t v) {
    if (v < -127) return -127;
    if (v >  127) return  127;
    return (int8_t)v;
}

static inline uint8_t clamp_u8(int32_t v) {
    if (v < 0)   return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

void calib_minmax(const float* x, int n, float* mn, float* mx) {
    if (n <= 0) { *mn = 0.0f; *mx = 0.0f; return; }
    float lo = x[0], hi = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < lo) lo = x[i];
        if (x[i] > hi) hi = x[i];
    }
    *mn = lo;
    *mx = hi;
}

static int cmp_f32(const void* a, const void* b) {
    float fa = *(const float*)a;
    float fb = *(const float*)b;
    return (fa > fb) - (fa < fb);
}

void calib_percentile(const float* x, int n, float p, float* mn, float* mx, float* scratch) {
    if (n <= 0) { *mn = 0.0f; *mx = 0.0f; return; }
    if (p >= 100.0f) { calib_minmax(x, n, mn, mx); return; }
    memcpy(scratch, x, (size_t)n * sizeof(float));
    qsort(scratch, (size_t)n, sizeof(float), cmp_f32);

    float tail = (100.0f - p) * 0.01f * 0.5f;
    int idx_lo = (int)(tail * (float)(n - 1));
    int idx_hi = (int)((1.0f - tail) * (float)(n - 1));
    if (idx_lo < 0) idx_lo = 0;
    if (idx_hi >= n) idx_hi = n - 1;
    *mn = scratch[idx_lo];
    *mx = scratch[idx_hi];
}

void quant_symmetric(const float* x, int n, int8_t* q, float* S) {
    float max_abs = 0.0f;
    for (int i = 0; i < n; ++i) {
        float a = fabsf(x[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0.0f) {
        *S = 1.0f;
        memset(q, 0, (size_t)n);
        return;
    }
    float scale = max_abs / 127.0f;
    float inv_scale = 1.0f / scale;
    *S = scale;
    for (int i = 0; i < n; ++i) {
        q[i] = clamp_i8_sym(round_ties_away_f32(x[i] * inv_scale));
    }
}

void quant_affine(const float* x, int n, uint8_t* q, float* S, int32_t* Z) {
    float mn = 0.0f, mx = 0.0f;
    calib_minmax(x, n, &mn, &mx);
    if (mn > 0.0f) mn = 0.0f;
    if (mx < 0.0f) mx = 0.0f;

    float span = mx - mn;
    if (span == 0.0f) {
        *S = 1.0f;
        *Z = 0;
        memset(q, 0, (size_t)n);
        return;
    }
    float scale = span / 255.0f;
    float inv_scale = 1.0f / scale;
    int32_t zp = round_ties_away_f32(-mn * inv_scale);
    if (zp < 0) zp = 0;
    if (zp > 255) zp = 255;

    *S = scale;
    *Z = zp;
    for (int i = 0; i < n; ++i) {
        q[i] = clamp_u8(round_ties_away_f32(x[i] * inv_scale) + zp);
    }
}

void quant_per_channel(const float* W, int O, int K, int8_t* q, float* S) {
    for (int o = 0; o < O; ++o) {
        quant_symmetric(W + (size_t)o * (size_t)K, K, q + (size_t)o * (size_t)K, &S[o]);
    }
}

void dequant_symmetric(const int8_t* q, int n, float S, float* out) {
    for (int i = 0; i < n; ++i) out[i] = (float)q[i] * S;
}

void dequant_affine(const uint8_t* q, int n, float S, int32_t Z, float* out) {
    for (int i = 0; i < n; ++i) out[i] = ((float)q[i] - (float)Z) * S;
}

void dequant_per_channel(const int8_t* q, int O, int K, const float* S, float* out) {
    for (int o = 0; o < O; ++o) {
        dequant_symmetric(q + (size_t)o * (size_t)K, K, S[o], out + (size_t)o * (size_t)K);
    }
}
