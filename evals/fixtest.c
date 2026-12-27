#include <cstdint>
#include <cmath>
#include <algorithm>
#include <cstdio>
using namespace std;

// ---- rounding variants ----
struct P{int64_t M;int shift;int64_t off;};
P base_params(double s){int e;double sig=frexp(s,&e);int sh=31-e;int64_t M=(int64_t)llround(sig*(1LL<<31));return {M,sh,(int64_t)1<<(sh-1)};}
P nudge_params(double s){int e;double sig=frexp(s,&e);int sh=31-e;int64_t M=(int64_t)llround(sig*(1LL<<31));int64_t off=((int64_t)1<<(sh-1))+((int64_t)1<<(sh-16));return {M,sh,off};}
int req(int32_t acc,P p){int64_t pr=(int64_t)acc*p.M;int32_t r=(int32_t)((pr+p.off)>>p.shift);return (int)clamp(r,-128,127);}

int main(){
    // the showcased case
    printf("acc=1700 scale=0.015:  true=%ld  base=%d  nudge=%d\n",
        lround(1700*0.015), req(1700,base_params(0.015)), req(1700,nudge_params(0.015)));

    // measure BIAS and abs-error over many (acc,scale) vs true round(acc*scale)
    double bias_b=0,bias_n=0,ae_b=0,ae_n=0; long N=0,wins_n=0,wins_b=0;
    for(double s=0.002; s<0.2; s*=1.07){
        P pb=base_params(s), pn=nudge_params(s);
        for(int acc=-4000; acc<=4000; acc+=7){
            double real=acc*s;
            // true nearest integer (clamped like int8 path)
            long t=lround(real); if(t>127)t=127; if(t<-128)t=-128;
            int rb=req(acc,pb), rn=req(acc,pn);
            bias_b+=(rb-t); bias_n+=(rn-t);
            ae_b+=fabs((double)rb-t); ae_n+=fabs((double)rn-t);
            if(abs(rn-(int)t)<abs(rb-(int)t))wins_n++;
            if(abs(rb-(int)t)<abs(rn-(int)t))wins_b++;
            N++;
        }
    }
    printf("\nover %ld (acc,scale) pairs vs true round(acc*scale):\n",N);
    printf("  BASE : mean signed bias=%+.4f   mean abs err=%.4f\n",bias_b/N,ae_b/N);
    printf("  NUDGE: mean signed bias=%+.4f   mean abs err=%.4f\n",bias_n/N,ae_n/N);
    printf("  nudge strictly closer: %ld cases   base strictly closer: %ld cases\n",wins_n,wins_b);
    return 0;
}
