#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstdio>
using namespace std;

struct R{int64_t p,q;};
R kuttaka(double a,int64_t maxq){int64_t p0=0,q0=1,p1=1,q1=0;double x=a;
  while(true){int64_t A=(int64_t)floor(x);int64_t p2=A*p1+p0,q2=A*q1+q0;if(q2>maxq)break;
    p0=p1;q0=q1;p1=p2;q1=q2;double r=x-A;if(r<1e-15)break;x=1.0/r;}return {p1,q1};}

inline double madhava_log2(double x){uint64_t b;memcpy(&b,&x,8);
  int e=(int)((b>>52)&0x7FF)-1023; b=(b&0x000FFFFFFFFFFFFFULL)|0x3FF0000000000000ULL;
  double m;memcpy(&m,&b,8); double u=(m-1)/(m+1),u2=u*u;
  double ln=2.0*u*(1.0+u2*(1.0/3.0+u2*(1.0/5.0))); return e+ln*1.44269504088896340736;}

int main(){
  // Kuttaka: exact rational
  double s=0.015; R k=kuttaka(s,1024);
  int64_t m=llround(s*65536.0); double pe=fabs(s-(double)m/65536.0), ke=fabs(s-(double)k.p/k.q);
  printf("== Kuttaka ==\n scale %.6f: pow2 %lld/65536 err=%.3e | kuttaka %lld/%lld err=%.3e\n",
    s,(long long)m,pe,(long long)k.p,(long long)k.q,ke);
  // but does it MATTER? INT8 quant step = scale; compare scale-error to quant resolution
  printf(" INT8 quant step itself = %.4f ; pow2 scale-err %.3e is %.1e of one step (negligible)\n",
    s, pe, pe/s);
  printf(" NOTE: hardware requant needs DYADIC (M>>n). p/q=%lld/%lld needs integer DIVIDE by %lld = slow\n",
    (long long)k.p,(long long)k.q,(long long)k.q);

  // madhava_log2: test the cherry-picked value vs a RANGE
  printf("\n== madhava_log2 ==\n");
  double pcherry=1.0/2048; printf(" cherry p=1/2048: madhava=%.12f std=%.12f diff=%.2e\n",
    madhava_log2(pcherry),log2(pcherry),fabs(madhava_log2(pcherry)-log2(pcherry)));
  double maxerr=0,at=0;
  for(double v=1.01; v<2.0; v+=0.001){double d=fabs(madhava_log2(v)-log2(v));if(d>maxerr){maxerr=d;at=v;}}
  printf(" MAX error over m in [1,2): %.3e at x=%.3f  (claimed <1e-10 is cherry-picked near m=1)\n",maxerr,at);
  // probabilities in entropy are in (0,1]; test those
  double pe2=0,at2=0;
  for(double v=1e-6; v<1.0; v*=1.2){double d=fabs(madhava_log2(v)-log2(v));if(d>pe2){pe2=d;at2=v;}}
  printf(" MAX error over p in (0,1): %.3e at p=%.4f\n",pe2,at2);
  return 0;
}
