#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
inline double mlog2(double x){uint64_t b;memcpy(&b,&x,8);int e=(int)((b>>52)&0x7FF)-1023;
  b=(b&0x000FFFFFFFFFFFFFULL)|0x3FF0000000000000ULL;double m;memcpy(&m,&b,8);
  double u=(m-1)/(m+1),u2=u*u;
  double poly=1.0+u2*(1.0/3+u2*(1.0/5+u2*(1.0/7+u2*(1.0/9+u2*(1.0/11)))));
  return e+2.0*u*poly*1.44269504088896340736;}
int main(){
  double me=0,wx=1; for(int i=0;i<1000000;i++){double x=1.0+(double)i/1000000.0;
    double er=fabs(mlog2(x)-log2(x));if(er>me){me=er;wx=x;}}
  printf("u^11 log2 [1,2) 1M sweep: worst=%.3e at x=%.6f\n",me,wx);
  double pe=0,px=0; for(double v=1e-6;v<1.0;v*=1.05){double er=fabs(mlog2(v)-log2(v));if(er>pe){pe=er;px=v;}}
  printf("probabilities (0,1): worst=%.3e at p=%.5f  (entropy needs ~1e-3, so fine)\n",pe,px);
  return 0;
}
