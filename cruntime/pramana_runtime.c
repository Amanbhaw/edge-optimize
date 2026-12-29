/* pramana_runtime.c — Zero-Dep C11 INT8 / Dual-INT8 Edge Inference Micro-Runtime
 * (reconstructed from spec; paste was markdown-corrupted). */
#include "pramana_runtime.h"
#include <string.h>
#include <stdio.h>

/* 1. ARENA ALLOCATOR */
void arena_init(PramanaArena* a, void* buffer, size_t capacity) {
    a->base = (uint8_t*)buffer; a->capacity = capacity; a->offset = 0; a->peak_bytes = 0;
}
void* arena_alloc(PramanaArena* a, size_t bytes, size_t align) {
    size_t mask = align - 1;
    size_t aligned = (a->offset + mask) & ~mask;
    if (aligned + bytes > a->capacity) return NULL;
    void* ptr = a->base + aligned;
    a->offset = aligned + bytes;
    if (a->offset > a->peak_bytes) a->peak_bytes = a->offset;
    return ptr;
}
void arena_reset(PramanaArena* a) { a->offset = 0; }

/* 2. FUSED REQUANT + INLINE ACTIVATION */
int8_t pramana_requant_act(int32_t acc, int32_t M0, uint32_t shift, int32_t out_zp,
                           int32_t act_type, const int8_t* act_lut) {
    int8_t q = pramana_requantize_fixed(acc, M0, shift, out_zp);
    if (act_type == ACT_RELU) {
        int8_t zq = (out_zp < -128) ? -128 : ((out_zp > 127) ? 127 : (int8_t)out_zp);
        if (q < zq) q = zq;
    } else if (act_type == ACT_RELU6) {
        int8_t zq = (out_zp < -128) ? -128 : ((out_zp > 127) ? 127 : (int8_t)out_zp);
        if (q < zq) q = zq;
        if (q > 127) q = 127;
    } else if (act_type == ACT_SILU_LUT && act_lut != NULL) {
        q = act_lut[(uint8_t)q];
    }
    return q;
}

/* 3. ZERO-IM2COL SLIDING-WINDOW CONV2D (NHWC) */
void pramana_conv2d_int8(const PramanaLayer* L, const int8_t* in_buf, int8_t* out_buf) {
    const int H=L->in_h, W=L->in_w, IC=L->in_c;
    const int OH=L->out_h, OW=L->out_w, OC=L->out_c;
    const int KH=L->k_h, KW=L->k_w, S=L->stride, P=L->pad;
    const int32_t a_zp=L->in_zp;
    for (int oh=0; oh<OH; ++oh) for (int ow=0; ow<OW; ++ow) {
        int8_t* out_px = out_buf + ((oh*OW+ow)*OC);
        for (int oc=0; oc<OC; ++oc) {
            int32_t acc = (L->bias_i32!=NULL) ? L->bias_i32[oc] : 0;
            const int8_t* w_oc = L->w_q1 + ((size_t)oc*KH*KW*IC);
            for (int kh=0; kh<KH; ++kh) {
                int ih = oh*S - P + kh; if (ih<0||ih>=H) continue;
                for (int kw=0; kw<KW; ++kw) {
                    int iw = ow*S - P + kw; if (iw<0||iw>=W) continue;
                    const int8_t* in_px = in_buf + ((size_t)(ih*W+iw)*IC);
                    const int8_t* w_k = w_oc + ((size_t)(kh*KW+kw)*IC);
                    for (int ic=0; ic<IC; ++ic)
                        acc += ((int32_t)in_px[ic]-a_zp)*(int32_t)w_k[ic];
                }
            }
            out_px[oc] = pramana_requant_act(acc, L->M0[oc], L->shift[oc], L->out_zp, L->act_type, L->act_lut);
        }
    }
}

/* 4. DUAL-RESIDUAL CONV2D (accuracy-sensitive, FP32 out) */
void pramana_conv2d_dual_int8(const PramanaLayer* L, const float* in_fp32, float* out_fp32, PramanaArena* scratch) {
    const int H=L->in_h, W=L->in_w, IC=L->in_c;
    const int OH=L->out_h, OW=L->out_w, OC=L->out_c;
    const int KH=L->k_h, KW=L->k_w, S=L->stride, P=L->pad;
    size_t in_elems = (size_t)H*W*IC;
    size_t saved = scratch->offset;
    int8_t* a1 = (int8_t*)arena_alloc(scratch, in_elems, 16);
    int8_t* a2 = (int8_t*)arena_alloc(scratch, in_elems, 16);
    if (!a1 || !a2) { scratch->offset = saved; return; }
    float sa1=0, sa2=0;
    quantize_dual(in_fp32, (int)in_elems, a1, a2, &sa1, &sa2);
    for (int oh=0; oh<OH; ++oh) for (int ow=0; ow<OW; ++ow) {
        float* out_px = out_fp32 + ((oh*OW+ow)*OC);
        for (int oc=0; oc<OC; ++oc) {
            int32_t c11=0,c12=0,c21=0,c22=0;
            const int8_t* w1=L->w_q1 + ((size_t)oc*KH*KW*IC);
            const int8_t* w2=L->w_q2 + ((size_t)oc*KH*KW*IC);
            for (int kh=0; kh<KH; ++kh) {
                int ih=oh*S-P+kh; if (ih<0||ih>=H) continue;
                for (int kw=0; kw<KW; ++kw) {
                    int iw=ow*S-P+kw; if (iw<0||iw>=W) continue;
                    size_t ii=(size_t)(ih*W+iw)*IC, wi=(size_t)(kh*KW+kw)*IC;
                    const int8_t *pa1=a1+ii,*pa2=a2+ii,*pw1=w1+wi,*pw2=w2+wi;
                    for (int ic=0; ic<IC; ++ic) {
                        int32_t va1=pa1[ic],va2=pa2[ic],vw1=pw1[ic],vw2=pw2[ic];
                        c11+=va1*vw1; c12+=va1*vw2; c21+=va2*vw1; c22+=va2*vw2;
                    }
                }
            }
            float s1=L->w_s1[oc], s2=L->w_s2[oc];
            float val = (float)c11*(sa1*s1)+(float)c12*(sa1*s2)+(float)c21*(sa2*s1)+(float)c22*(sa2*s2);
            if (L->bias_f32!=NULL) val += L->bias_f32[oc];
            if (L->act_type==ACT_RELU && val<0.0f) val=0.0f;
            if (L->act_type==ACT_RELU6){ if(val<0.0f)val=0.0f; if(val>6.0f)val=6.0f; }
            out_px[oc]=val;
        }
    }
    scratch->offset = saved;
}

/* 5. POOLING / ADD / CONCAT */
void pramana_maxpool2d_int8(const PramanaLayer* L, const int8_t* in_buf, int8_t* out_buf) {
    const int H=L->in_h, W=L->in_w, C=L->in_c, OH=L->out_h, OW=L->out_w;
    for (int oh=0; oh<OH; ++oh) for (int ow=0; ow<OW; ++ow) {
        int8_t* out_px = out_buf + ((oh*OW+ow)*C);
        for (int c=0;c<C;++c) out_px[c]=-128;
        for (int kh=0; kh<L->k_h; ++kh) {
            int ih=oh*L->stride-L->pad+kh; if (ih<0||ih>=H) continue;
            for (int kw=0; kw<L->k_w; ++kw) {
                int iw=ow*L->stride-L->pad+kw; if (iw<0||iw>=W) continue;
                const int8_t* in_px = in_buf + ((size_t)(ih*W+iw)*C);
                for (int c=0;c<C;++c) if (in_px[c]>out_px[c]) out_px[c]=in_px[c];
            }
        }
    }
}
void pramana_avgpool2d_int8(const PramanaLayer* L, const int8_t* in_buf, int8_t* out_buf) {
    const int H=L->in_h, W=L->in_w, C=L->in_c, OH=L->out_h, OW=L->out_w;
    for (int oh=0; oh<OH; ++oh) for (int ow=0; ow<OW; ++ow) {
        int8_t* out_px = out_buf + ((oh*OW+ow)*C);
        for (int c=0;c<C;++c) {
            int32_t sum=0,count=0;
            for (int kh=0; kh<L->k_h; ++kh) {
                int ih=oh*L->stride-L->pad+kh; if (ih<0||ih>=H) continue;
                for (int kw=0; kw<L->k_w; ++kw) {
                    int iw=ow*L->stride-L->pad+kw; if (iw<0||iw>=W) continue;
                    sum += (int32_t)in_buf[(size_t)(ih*W+iw)*C+c]; count++;
                }
            }
            int32_t avg = (count>0) ? ((sum>=0)?(sum+count/2)/count:(sum-count/2)/count) : 0;
            if (avg<-128) avg=-128; if (avg>127) avg=127;
            out_px[c]=(int8_t)avg;
        }
    }
}
void pramana_add_int8(const int8_t* a, const int8_t* b, int8_t* out, size_t n,
                      int32_t zp_a, int32_t M0_a, uint32_t sh_a,
                      int32_t zp_b, int32_t M0_b, uint32_t sh_b, int32_t zp_out) {
    for (size_t i=0;i<n;++i) {
        int32_t qa = pramana_requantize_fixed((int32_t)a[i]-zp_a, M0_a, sh_a, 0);
        int32_t qb = pramana_requantize_fixed((int32_t)b[i]-zp_b, M0_b, sh_b, 0);
        int32_t res = qa + qb + zp_out;
        if (res<-128) res=-128; if (res>127) res=127;
        out[i]=(int8_t)res;
    }
}
void pramana_concat_c_int8(const int8_t* a, int32_t c_a, const int8_t* b, int32_t c_b,
                           int8_t* out, int32_t spatial_hw) {
    for (int32_t p=0;p<spatial_hw;++p) {
        int8_t* dst = out + (size_t)p*(c_a+c_b);
        memcpy(dst, a+(size_t)p*c_a, (size_t)c_a);
        memcpy(dst+c_a, b+(size_t)p*c_b, (size_t)c_b);
    }
}

/* 6. TINY GRAPH EXECUTOR */
int pramana_run_graph(const PramanaLayer* layers, int num_layers,
                      uint8_t* arena_mem, size_t arena_cap, size_t* out_peak_bytes) {
    PramanaArena arena; arena_init(&arena, arena_mem, arena_cap);
    for (int i=0;i<num_layers;++i) {
        const PramanaLayer* L = &layers[i];
        size_t req_end = L->out_offset + (size_t)L->out_h*L->out_w*L->out_c*(L->is_dual?sizeof(float):sizeof(int8_t));
        if (req_end > arena.capacity) return -(i+1);
        if (req_end > arena.peak_bytes) arena.peak_bytes = req_end;
        arena.offset = req_end;
        uint8_t* in_ptr = arena_mem + L->in_offset;
        uint8_t* out_ptr = arena_mem + L->out_offset;
        if (L->op_type == OP_CONV2D) {
            if (L->is_dual) pramana_conv2d_dual_int8(L, (const float*)in_ptr, (float*)out_ptr, &arena);
            else pramana_conv2d_int8(L, (const int8_t*)in_ptr, (int8_t*)out_ptr);
        } else if (L->op_type == OP_GEMM) {
            if (L->is_dual) {
                size_t M=(size_t)L->in_h, K=(size_t)L->in_c, N=(size_t)L->out_c;
                size_t saved=arena.offset;
                int8_t* a1=(int8_t*)arena_alloc(&arena, M*K, 16);
                int8_t* a2=(int8_t*)arena_alloc(&arena, M*K, 16);
                if (!a1||!a2) return -(i+1);
                float sa1=0, sa2=0;
                quantize_dual((const float*)in_ptr, (int)(M*K), a1, a2, &sa1, &sa2);
                gemm_dual_int8(a1,a2,L->w_q1,L->w_q2,L->bias_f32,(float*)out_ptr,M,N,K,sa1,sa2,L->w_s1,L->w_s2);
                arena.offset=saved;
            } else {
                pramana_gemm_int8((const int8_t*)in_ptr, L->w_q1, L->bias_i32, (int8_t*)out_ptr,
                    (size_t)L->in_h, (size_t)L->out_c, (size_t)L->in_c, L->in_zp, L->M0, L->shift, L->out_zp);
            }
        } else if (L->op_type == OP_MAXPOOL2D) {
            pramana_maxpool2d_int8(L, (const int8_t*)in_ptr, (int8_t*)out_ptr);
        } else if (L->op_type == OP_AVGPOOL2D) {
            pramana_avgpool2d_int8(L, (const int8_t*)in_ptr, (int8_t*)out_ptr);
        } else if (L->op_type == OP_CONCAT) {
            const uint8_t* in2_ptr = arena_mem + L->in2_offset;
            int32_t c_a=L->in_c, c_b=L->out_c-c_a;
            pramana_concat_c_int8((const int8_t*)in_ptr, c_a, (const int8_t*)in2_ptr, c_b, (int8_t*)out_ptr, L->in_h*L->in_w);
        }
    }
    if (out_peak_bytes) *out_peak_bytes = arena.peak_bytes;
    return 0;
}

/* 7. BUILD SELF-TEST */
int pramana_runtime_selftest(void) {
    if (pramana_selftest_all() != 0) return 1;
    uint8_t arena[64] = {0};
    int8_t* in_img = (int8_t*)(arena + 0);
    in_img[0]=10; in_img[1]=-20; in_img[2]=30; in_img[3]=40;
    int8_t w[1] = { 2 };
    int32_t bias[1] = { 0 };
    int32_t M0[1] = { 1073741824 };  /* 0.5 */
    uint32_t sh[1] = { 0 };
    PramanaLayer layers[2];
    memset(layers, 0, sizeof(layers));
    layers[0].op_type=OP_CONV2D; layers[0].act_type=ACT_RELU;
    layers[0].in_h=2; layers[0].in_w=2; layers[0].in_c=1;
    layers[0].out_h=2; layers[0].out_w=2; layers[0].out_c=1;
    layers[0].k_h=1; layers[0].k_w=1; layers[0].stride=1; layers[0].pad=0;
    layers[0].in_offset=0; layers[0].out_offset=16;
    layers[0].w_q1=w; layers[0].bias_i32=bias; layers[0].M0=M0; layers[0].shift=sh;
    layers[1].op_type=OP_MAXPOOL2D;
    layers[1].in_h=2; layers[1].in_w=2; layers[1].in_c=1;
    layers[1].out_h=1; layers[1].out_w=1; layers[1].out_c=1;
    layers[1].k_h=2; layers[1].k_w=2; layers[1].stride=2; layers[1].pad=0;
    layers[1].in_offset=16; layers[1].out_offset=32;
    size_t peak=0;
    int rc = pramana_run_graph(layers, 2, arena, sizeof(arena), &peak);
    if (rc != 0 || arena[32] != 40 || peak != 33) {
        fprintf(stderr, "[FAIL] Runtime selftest: rc=%d out=%d peak=%zu\n", rc, arena[32], (size_t)peak);
        return 1;
    }
    return 0;
}
