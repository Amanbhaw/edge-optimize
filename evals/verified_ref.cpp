// verified_ref.cpp -- the ONLY algorithms from this eval suite that passed 100% on measurement.
// REFERENCE ONLY: ONNX Runtime / TensorRT already do BN-fold, Winograd and memory planning in
// optimized C++/CUDA (see emit_trt). This file documents the math; it is not a runtime.
// Build+self-check:  g++ -O3 verified_ref.cpp -o /tmp/vref && /tmp/vref
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdio>

// 1. Montgomery/Hensel modular inverse mod 2^32 (Aryabhata Kuttaka = linear congruence).
//    Verified: exact divisibility over all 4,294,967,296 uint32 (evals/modinv.cpp).
constexpr uint32_t modinv32(uint32_t odd_d){uint32_t v=odd_d;v*=2U-odd_d*v;v*=2U-odd_d*v;v*=2U-odd_d*v;return v;}
inline bool exact_div_200(uint32_t n,uint32_t&q){
    constexpr uint32_t INV25=modinv32(25U),MAXQ=0xFFFFFFFFU/25U;
    if(n&7U)return false; q=(n>>3)*INV25; if(q>MAXQ)return false; return true;}

// 2. SWAR INT8 non-zero (sparsity) counter. Verified exact incl 0x80 (-128) (evals/swarpop.cpp).
size_t count_nonzero_int8(const int8_t*d,size_t len){
    size_t nz=0,nw=len/8; const uint64_t*w=reinterpret_cast<const uint64_t*>(d);
    for(size_t i=0;i<nw;++i){uint64_t x=w[i];
        uint64_t any=(x|((x&0x7F7F7F7F7F7F7F7FULL)+0x7F7F7F7F7F7F7F7FULL))&0x8080808080808080ULL;
        nz+=(size_t)__builtin_popcountll(any);}
    for(size_t j=nw*8;j<len;++j) if(d[j])nz++;
    return nz;}

// 3. Conv+BatchNorm folding (affine composition). Verified 5.7e-6 vs separate (evals/bnfold.c).
void fold_conv_bn(float*W,float*b,const float*g,const float*be,const float*mu,const float*var,
                  float eps,int Cout,int K){
    for(int c=0;c<Cout;++c){float s=g[c]/std::sqrt(var[c]+eps);
        if(b)b[c]=(b[c]-mu[c])*s+be[c];
        float*wr=W+(size_t)c*K; for(int k=0;k<K;++k)wr[k]*=s;}}

// 4. Winograd F(2,3): 6 MUL -> 4 MUL. Verified 2.2e-16 exact (evals/wino.c).
void winograd_f23_filter(const float g[3],float u[4]){
    u[0]=g[0];u[1]=0.5f*(g[0]+g[1]+g[2]);u[2]=0.5f*(g[0]-g[1]+g[2]);u[3]=g[2];}
void winograd_f23_eval(const float d[4],const float u[4],float y[2]){
    float v0=d[0]-d[2],v1=d[1]+d[2],v2=d[2]-d[1],v3=d[1]-d[3];
    float m0=u[0]*v0,m1=u[1]*v1,m2=u[2]*v2,m3=u[3]*v3;
    y[0]=m0+m1+m2; y[1]=m1-m2-m3;}

// 5. AWQ salient-channel symmetric INT4 group-128 quantizer. Verified ~26% lower RMSE (evals/int4.py).
//    Returns packed dequantized weights for measurement (not a deployable graph; use MatMulNBits).
void quantize_int4_awq(const float*W,const float*act_abs_mean,int out,int inn,float alpha,
                       std::vector<float>&Wdeq){
    const int G=128; Wdeq.assign((size_t)out*inn,0.0f);
    std::vector<float> s(inn,1.0f);
    if(act_abs_mean){double sum=0; for(int j=0;j<inn;++j){s[j]=std::pow((double)act_abs_mean[j]+1e-8,alpha);sum+=s[j];}
        float m=(float)(sum/inn); for(int j=0;j<inn;++j)s[j]/=m;}
    for(int r=0;r<out;++r)for(int g0=0;g0<inn;g0+=G){int e=std::min(g0+G,inn);
        float mx=1e-8f; for(int j=g0;j<e;++j)mx=std::max(mx,std::fabs(W[r*inn+j]*s[j]));
        float sc=mx/7.0f;
        for(int j=g0;j<e;++j){float ws=W[r*inn+j]*s[j];
            int q=std::clamp((int)std::llround(ws/sc),-8,7); Wdeq[r*inn+j]=q*sc/s[j];}}}

int main(){
    uint32_t q; bool ok=exact_div_200(600,q);   // call FIRST (arg eval order is unspecified in printf)
    printf("1) modinv exact_div_200(600)=%s q=%u (expect yes,3)\n", ok?"yes":"no", q);
    int8_t buf[8]={0,-128,0,5,0,0,0,0}; printf("2) sparsity nonzero=%zu (expect 2)\n",count_nonzero_int8(buf,8));
    float W[1]={0.5f},b[1]={0.1f},g[1]={1.2f},be[1]={0.3f},mu[1]={0.8f},var[1]={0.0399f};
    fold_conv_bn(W,b,g,be,mu,var,0.0001f,1,1); printf("3) BN-fold W'=%.2f b'=%.2f (expect 3.00,-3.90)\n",W[0],b[0]);
    float gg[3]={2,1,3},dd[4]={1,2,3,4},u[4],y[2]; winograd_f23_filter(gg,u); winograd_f23_eval(dd,u,y);
    printf("4) winograd y0=%.1f y1=%.1f (expect 13,19)\n",y[0],y[1]);
    printf("5) quantize_int4_awq: see evals/int4.py for the 26%% RMSE measurement\n");
    return 0;
}
