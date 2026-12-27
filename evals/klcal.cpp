#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <random>
using namespace std;
class KL{
public: static constexpr int FB=2048,QB=128;
private: array<double,FB> hist{}; double mx=0,tot=0;
public:
 void reset(double m){hist.fill(0);mx=m;tot=0;}
 void observe(const float*d,size_t n){if(mx<=0)return;double iw=(double)FB/mx;
   for(size_t i=0;i<n;i++){double v=fabs((double)d[i]);int k=(int)(v*iw);if(k>=FB)k=FB-1;hist[k]++;tot++;}}
 double entropy()const{if(tot<=0)return 0;double h=0;for(int i=0;i<FB;i++)if(hist[i]>0){double p=hist[i]/tot;h-=p*log2(p);}return h;}
 double thr(double*mk=0)const{if(tot<=0)return mx;
   array<double,FB+1> pm{}; array<int,FB+1> pn{};
   for(int i=0;i<FB;i++){pm[i+1]=pm[i]+hist[i];pn[i+1]=pn[i]+(hist[i]>0?1:0);}
   double bk=numeric_limits<double>::infinity();int bt=FB;
   for(int t=QB;t<=FB;t++){double om=pm[FB]-pm[t];double kl=0;bool ok=true;double step=(double)t/QB;
     for(int q=0;q<QB;q++){int s=(int)llround(q*step),e=(int)llround((q+1)*step);if(e>t)e=t;if(s>=e)continue;
       double bm=pm[e]-pm[s];int nz=pn[e]-pn[s];if(q==QB-1)bm+=om;
       if(bm>0){if(nz==0){ok=false;break;}double qp=(bm/tot)/nz;if(qp<=1e-15){ok=false;break;}
         for(int i=s;i<e;i++){double pi=hist[i];if(i==t-1)pi+=om;if(pi>0){pi/=tot;kl+=pi*log2(pi/qp);}}}}
     if(ok&&kl<bk){bk=kl;bt=t;}}
   if(mk)*mk=bk; return (double)bt/FB*mx;}
};
int main(){
  mt19937 g(0); normal_distribution<float> nd(0,0.5); uniform_real_distribution<float> ud(-5,5);
  int N=100000; vector<float> real(N),uni(N);
  for(int i=0;i<N;i++){real[i]=fabs(nd(g)); if(i%3000==0)real[i]*=40; uni[i]=ud(g);}
  double mr=0,mu=0; for(float v:real)mr=max(mr,(double)fabs(v)); for(float v:uni)mu=max(mu,(double)fabs(v));
  KL c; c.reset(mr); c.observe(real.data(),N); double kl; double T=c.thr(&kl);
  printf("REAL heavy-tail : T=%.3f  scale=T/127=%.5f  KL=%.4f  entropy=%.2f bits\n",T,T/127,kl,c.entropy());
  KL c2; c2.reset(mu); c2.observe(uni.data(),N);
  printf("UNIFORM noise   : entropy=%.2f bits  (guard <9.5 = real -> this is %s)\n",
    c2.entropy(), c2.entropy()<9.5?"wrongly REAL":"correctly REJECTED");
  return 0;
}
