#ifndef PRAMANA_RUNTIME_H
#define PRAMANA_RUNTIME_H

#include "pramana_core.h"
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    OP_CONV2D = 1, OP_GEMM = 2, OP_MAXPOOL2D = 3,
    OP_AVGPOOL2D = 4, OP_ADD = 5, OP_CONCAT = 6
} PramanaOpType;

typedef enum {
    ACT_NONE = 0, ACT_RELU = 1, ACT_RELU6 = 2, ACT_SILU_LUT = 3
} PramanaActType;

typedef struct {
    uint8_t* base; size_t capacity; size_t offset; size_t peak_bytes;
} PramanaArena;

void arena_init(PramanaArena* a, void* buffer, size_t capacity);
void* arena_alloc(PramanaArena* a, size_t bytes, size_t align);
void arena_reset(PramanaArena* a);

typedef struct {
    int32_t op_type; int32_t act_type; int32_t is_dual;
    int32_t in_h, in_w, in_c;
    int32_t out_h, out_w, out_c;
    int32_t k_h, k_w, stride, pad;
    size_t in_offset; size_t in2_offset; size_t out_offset;
    int32_t in_zp; int32_t out_zp;
    float in_scale; float in_scale2; float out_scale;
    const int8_t* w_q1; const int8_t* w_q2;
    const int32_t* bias_i32; const float* bias_f32;
    const int32_t* M0; const uint32_t* shift;
    const float* w_s1; const float* w_s2;
    const int8_t* act_lut;
} PramanaLayer;

int8_t pramana_requant_act(int32_t acc, int32_t M0, uint32_t shift, int32_t out_zp,
                           int32_t act_type, const int8_t* act_lut);
void pramana_conv2d_int8(const PramanaLayer* L, const int8_t* in_buf, int8_t* out_buf);
void pramana_conv2d_dual_int8(const PramanaLayer* L, const float* in_fp32, float* out_fp32, PramanaArena* scratch);
void pramana_maxpool2d_int8(const PramanaLayer* L, const int8_t* in_buf, int8_t* out_buf);
void pramana_avgpool2d_int8(const PramanaLayer* L, const int8_t* in_buf, int8_t* out_buf);
void pramana_add_int8(const int8_t* a, const int8_t* b, int8_t* out, size_t n,
                      int32_t zp_a, int32_t M0_a, uint32_t sh_a,
                      int32_t zp_b, int32_t M0_b, uint32_t sh_b, int32_t zp_out);
void pramana_concat_c_int8(const int8_t* a, int32_t c_a, const int8_t* b, int32_t c_b,
                           int8_t* out, int32_t spatial_hw);
int pramana_run_graph(const PramanaLayer* layers, int num_layers,
                      uint8_t* arena_mem, size_t arena_cap, size_t* out_peak_bytes);
int pramana_runtime_selftest(void);

#ifdef __cplusplus
}
#endif
#endif
