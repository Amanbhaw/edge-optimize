#ifndef PRAMANA_CORE_H
#define PRAMANA_CORE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --- Reused from pramana_core.c --- */
int8_t pramana_requantize_fixed(int32_t acc, int32_t M0, uint32_t shift, int32_t out_zp);
void pramana_gemm_int8(
    const int8_t* restrict A, const int8_t* restrict B_T, const int32_t* restrict bias,
    int8_t* restrict C, size_t M, size_t N, size_t K,
    int32_t a_zp, const int32_t* restrict M0, const uint32_t* restrict shift, int32_t c_zp
);
uint64_t pramana_digest_bytes(const void* data, size_t len);

/* --- Step 0: quantize.c --- */
void calib_minmax(const float* x, int n, float* mn, float* mx);
void calib_percentile(const float* x, int n, float p, float* mn, float* mx, float* scratch);
void quant_symmetric(const float* x, int n, int8_t* q, float* S);
void quant_affine(const float* x, int n, uint8_t* q, float* S, int32_t* Z);
void quant_per_channel(const float* W, int O, int K, int8_t* q, float* S);
void dequant_symmetric(const int8_t* q, int n, float S, float* out);
void dequant_affine(const uint8_t* q, int n, float S, int32_t Z, float* out);
void dequant_per_channel(const int8_t* q, int O, int K, const float* S, float* out);

/* --- Step 2: dual_int8.c --- */
void quantize_dual(const float* x, int n, int8_t* q1, int8_t* q2, float* s1, float* s2);
void quantize_dual_per_channel(
    const float* W, int O, int K,
    int8_t* q1, int8_t* q2, float* s1, float* s2
);
void dequant_dual(const int8_t* q1, const int8_t* q2, int n, float s1, float s2, float* out);
void gemm_dual_int8(
    const int8_t* restrict A1, const int8_t* restrict A2,
    const int8_t* restrict B1_T, const int8_t* restrict B2_T,
    const float* restrict bias, float* restrict C_out,
    size_t M, size_t N, size_t K,
    float sa1, float sa2,
    const float* restrict sb1, const float* restrict sb2
);
int pramana_selftest_all(void);

#ifdef __cplusplus
}
#endif

#endif /* PRAMANA_CORE_H */
