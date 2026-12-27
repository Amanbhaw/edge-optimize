#include <cstdint>
#include <cmath>
#include <algorithm>
#include <cstdio>
using namespace std;

struct KS{int64_t M;int shift;};
KS derive(double s){int e;double sig=frexp(s,&e);return {(int64_t)llround(sig*(1LL<<31)),31-e};}

// their banker's (round-half-to-even)
int bankers(int32_t acc,KS ks){
    int64_t prod=(int64_t)acc*ks.M;
    int64_t half=1LL<<(ks.shift-1), mask=(1LL<<ks.shift)-1;
    int64_t rem=prod&mask, quot=prod>>ks.shift;
    if(rem>half||(rem==half&&(quot&1LL)))quot++;
    return (int)clamp<int64_t>(quot,-128,127);
}
// base round-half-up (my earlier one)
int halfup(int32_t acc,KS ks){
    int64_t prod=(int64_t)acc*ks.M;
    int32_t r=(int32_t)((prod+(1LL<<(ks.shift-1)))>>ks.shift);
    return (int)clamp(r,-128,127);
}

int main(){
    // their harness: scale 0.015, ref = nearbyint(acc*0.015) (to-even)
    {KS ks=derive(0.015); long m=0; double b=0;
     for(int acc=-50000;acc<50000;++acc){int g=bankers(acc,ks);
        int ref=(int)clamp((int)nearbyint(acc*0.015),-128,127);
        if(g==ref)m++; b+=(g-ref);}
     printf("[their harness] bankers matches: %ld/100000  mean bias %.6f\n",m,b/100000.0);}

    // broad: banker's vs half-up, bias over many scales (ref = to-even nearbyint)
    double bb=0,bu=0; long N=0,beq=0;
    for(double s=0.002;s<0.2;s*=1.03)for(int acc=-6000;acc<=6000;acc+=3){
        KS ks=derive(s);
        int rb=bankers(acc,ks), ru=halfup(acc,ks);
        int ref=(int)clamp((int)nearbyint(acc*s),-128,127);
        bb+=(rb-ref); bu+=(ru-ref); if(rb==ru)beq++; N++;
    }
    printf("[broad %ld] bankers mean bias %+.5f | half-up mean bias %+.5f | identical %ld (%.1f%%)\n",
        N,bb/N,bu/N,beq,100.0*beq/N);

    // Katapayadi fingerprint collision test
    auto fp=[](const uint8_t*d,size_t n){uint64_t st=0,MOD=1000000000000000003ULL;
        for(size_t i=0;i<n;i++)st=(st*10ULL+(d[i]%10))%MOD; return st;};
    uint8_t a[8]={1,2,3,4,5,6,7,8};
    uint8_t c[8]={1,2,3,4,5,6,7,8}; c[3]+=10; // change byte by +10
    uint8_t d[8]={11,12,13,14,15,16,17,18}; // every byte +10
    printf("\n[Katapayadi fp] base=%llu\n",(unsigned long long)fp(a,8));
    printf("  byte[3] +10 (4->14): %llu  %s\n",(unsigned long long)fp(c,8), fp(c,8)==fp(a,8)?"COLLISION!":"diff");
    printf("  every byte +10     : %llu  %s\n",(unsigned long long)fp(d,8), fp(d,8)==fp(a,8)?"COLLISION!":"diff");
    return 0;
}
