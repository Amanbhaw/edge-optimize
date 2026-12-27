#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>

constexpr uint16_t FP16_SIX=0x4600;
inline uint16_t fp16_relu6_bitwise(uint16_t h){
    uint16_t neg=(uint16_t)((int16_t)h>>15);
    uint16_t rv=h&~neg;
    int32_t diff=(int32_t)FP16_SIX-(int32_t)rv;
    uint16_t gt=(uint16_t)(diff>>31);
    return (uint16_t)((rv&~gt)|(FP16_SIX&gt));
}
// reference via actual float
static float h2f(uint16_t h){
    uint32_t s=(h>>15)&1,e=(h>>10)&0x1f,m=h&0x3ff,bits;
    if(e==0){ if(m==0)bits=s<<31; else{e=127-15+1;while(!(m&0x400)){m<<=1;e--;}m&=0x3ff;bits=(s<<31)|(e<<23)|(m<<13);} }
    else if(e==0x1f) bits=(s<<31)|(0xff<<23)|(m<<13);
    else bits=(s<<31)|((e-15+127)<<23)|(m<<13);
    float f; memcpy(&f,&bits,4); return f;
}
static uint16_t f2h(float f){ // round-to-nearest, enough for relu6 outputs (0,6,finite)
    uint32_t b; memcpy(&b,&f,4);
    uint32_t s=(b>>31)&1,e=(b>>23)&0xff,m=b&0x7fffff;
    if(e==0xff) return (uint16_t)((s<<15)|(0x1f<<10)|(m?0x200:0));
    int ne=(int)e-127+15;
    if(ne>=0x1f) return (uint16_t)((s<<15)|(0x1f<<10));
    if(ne<=0) return (uint16_t)(s<<15);
    uint16_t mm=(uint16_t)(m>>13);
    uint32_t rem=m&0x1fff; if(rem>0x1000||(rem==0x1000&&(mm&1))) mm++;
    return (uint16_t)((s<<15)|(ne<<10)|mm);
}
int main(){
    long mis=0,finite=0; uint16_t first=0; int fset=0;
    for(uint32_t h=0; h<65536; ++h){
        float f=h2f((uint16_t)h);
        if(std::isnan(f)) continue;            // skip NaN (relu6 undefined)
        finite++;
        float r=f<0?0.f:(f>6.f?6.f:f);
        uint16_t ref=f2h(r); if(r==0.f)ref=0; if(r==6.f)ref=FP16_SIX;
        uint16_t got=fp16_relu6_bitwise((uint16_t)h);
        // normalize -0 ref
        if(got!=ref){ mis++; if(!fset){first=(uint16_t)h;fset=1;} }
    }
    printf("fp16_relu6_bitwise vs reference over %ld finite values: %ld mismatches\n",finite,mis);
    if(fset){float f=h2f(first);printf("  first mismatch: 0x%04X (=%g) got 0x%04X ref 0x%04X\n",
        first,f,fp16_relu6_bitwise(first),f2h(f<0?0.f:(f>6.f?6.f:f)));}
    // check inf handling
    printf("  +inf(0x7C00)->0x%04X   (relu6(inf) should be 6.0=0x4600)\n",fp16_relu6_bitwise(0x7C00));
    return 0;
}
