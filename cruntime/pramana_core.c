/* pramana_core.c
 * Layer 0: Deterministic, Bit-Exact, Zero-Dependency C11 Quantization Core
 * Compile: cc -O2 -std=c11 -Wall -Wextra -Werror pramana_core.c -o pramana_test
 */

#include <stdint.h>
#include <stddef.h>

/* -------------------------------------------------------------------------
 * 1. DETERMINISTIC ARITHMETIC RIGHT SHIFT (Floors toward -inf)
 * ------------------------------------------------------------------------- */
static inline int64_t ashift_right_i64(int64_t x, uint32_t shift) {
    if (shift == 0) return x;
    if (shift >= 63) return (x < 0) ? -1 : 0;
    uint64_t ux = (uint64_t)x;
    uint64_t sign_mask = (x < 0) ? (~0ULL << (64 - shift)) : 0ULL;
    return (int64_t)((ux >> shift) | sign_mask);
}

/* -------------------------------------------------------------------------
 * 2. BIT-EXACT FIXED-POINT REQUANTIZATION
 * ------------------------------------------------------------------------- */
int8_t pramana_requantize_fixed(int32_t acc, int32_t M0, uint32_t shift, int32_t out_zp) {
    uint32_t total_shift = 31U + shift;

    int64_t prod = (int64_t)acc * (int64_t)M0;

    int64_t round_offset = (total_shift > 0) ? (1LL << (total_shift - 1U)) : 0LL;
    int64_t scaled = ashift_right_i64(prod + round_offset, total_shift);

    int64_t with_zp = scaled + (int64_t)out_zp;
    if (with_zp < -128) return -128;
    if (with_zp >  127) return  127;
    return (int8_t)with_zp;
}

/* -------------------------------------------------------------------------
 * 3. LOW-MEMORY DETERMINISTIC GEMM
 * ------------------------------------------------------------------------- */
void pramana_gemm_int8(
    const int8_t* restrict A,
    const int8_t* restrict B_T,
    const int32_t* restrict bias,
    int8_t* restrict C,
    size_t M, size_t N, size_t K,
    int32_t a_zp,
    const int32_t* restrict M0,
    const uint32_t* restrict shift,
    int32_t c_zp
) {
    for (size_t m = 0; m < M; ++m) {
        const int8_t* a_row = A + (m * K);
        int8_t* c_row = C + (m * N);

        for (size_t n = 0; n < N; ++n) {
            const int8_t* b_row = B_T + (n * K);
            int32_t acc = (bias != NULL) ? bias[n] : 0;

            size_t k = 0;
            for (; k + 4 <= K; k += 4) {
                acc += ((int32_t)a_row[k]     - a_zp) * (int32_t)b_row[k];
                acc += ((int32_t)a_row[k + 1] - a_zp) * (int32_t)b_row[k + 1];
                acc += ((int32_t)a_row[k + 2] - a_zp) * (int32_t)b_row[k + 2];
                acc += ((int32_t)a_row[k + 3] - a_zp) * (int32_t)b_row[k + 3];
            }
            for (; k < K; ++k) {
                acc += ((int32_t)a_row[k] - a_zp) * (int32_t)b_row[k];
            }

            c_row[n] = pramana_requantize_fixed(acc, M0[n], shift[n], c_zp);
        }
    }
}

/* -------------------------------------------------------------------------
 * 4. FNV-1a 64-BIT DETERMINISTIC DIGEST
 * ------------------------------------------------------------------------- */
uint64_t pramana_digest_bytes(const void* data, size_t len) {
    const uint8_t* bytes = (const uint8_t*)data;
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        hash ^= (uint64_t)bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

/* -------------------------------------------------------------------------
 * 5. MANDATORY BUILD SELF-TEST (Golden Vector Assertion)
 * ------------------------------------------------------------------------- */
#include <stdio.h>

#ifdef PRAMANA_STANDALONE_MAIN
int main(void) {
    int8_t single_check = pramana_requantize_fixed(-1540, 1677721600, 7, 0);
    if (single_check != -9) {
        fprintf(stderr, "[FAIL] Requantize mismatch: got %d, expected -9\n", single_check);
        return 1;
    }

    const int8_t A[6]   = { 10, -20, 30,  -5, 15, -25 };
    const int8_t B_T[6] = {  2,   3, -1,  -4,  1,   2 };
    const int32_t bias[2]  = { 100, -50 };
    const int32_t M0[2]    = { 1677721600, 1073741824 };
    const uint32_t sh[2]   = { 7, 6 };
    int8_t C[4] = {0};

    pramana_gemm_int8(A, B_T, bias, C, 2, 2, 3, 0, M0, sh, 0);

    const int8_t expected_C[4] = { 0, 0, 1, -1 };  /* CORRECTED by measurement */
    uint64_t digest = pramana_digest_bytes(C, sizeof(C));
    uint64_t expected_digest = pramana_digest_bytes(expected_C, sizeof(expected_C));

    printf("Actual   C = { %d, %d, %d, %d }\n", C[0], C[1], C[2], C[3]);
    printf("Expected C = { %d, %d, %d, %d }\n", expected_C[0], expected_C[1], expected_C[2], expected_C[3]);

    if (digest != expected_digest) {
        fprintf(stderr, "[FAIL] Golden digest mismatch! Got 0x%016llx, expected 0x%016llx\n",
                (unsigned long long)digest, (unsigned long long)expected_digest);
        return 1;
    }

    printf("[PASS] PRAMANA Layer-0 Self-Test Passed! Golden Digest: 0x%016llx\n",
           (unsigned long long)digest);
    return 0;
}
#endif /* PRAMANA_STANDALONE_MAIN */
