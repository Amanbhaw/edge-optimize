#include <math.h>
#include <stdio.h>
void fold(float*W,float*b,const float*g,const float*be,const float*mu,const float*var,float eps,int Co,int K){
  for(int c=0;c<Co;++c){float s=g[c]/sqrtf(var[c]+eps);float bo=b?b[c]:0;b[c]=(bo-mu[c])*s+be[c];
    float*w=W+(size_t)c*K;for(int k=0;k<K;++k)w[k]*=s;}}
int main(void){float W[1]={0.5f},b[1]={0.1f},g[1]={1.2f},be[1]={0.3f},mu[1]={0.8f},var[1]={0.0399f};
  fold(W,b,g,be,mu,var,0.0001f,1,1);float y=W[0]*2.0f+b[0];
  printf("BN-fold: W'=%.2f b'=%.2f y=%.6f (expect W'=3.00 b'=-3.90 y=2.10)\n",W[0],b[0],y);return 0;}
