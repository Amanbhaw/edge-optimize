#include <cstdint>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
using namespace std;
using namespace std::chrono;

struct QuantParams { int32_t multiplier; int shift; int8_t zero_point; };

QuantParams compute_dyadic_scale(float real_scale){
    int exp; float sig=frexp(real_scale,&exp);
    int32_t M=(int32_t)llround((double)sig*(1LL<<31));
    return {M,31-exp,0};
}

// their fused kernel (naive scalar triple loop)
void fused_int8_gemm_tile(const int8_t*A,const int8_t*B,int8_t*C,int M,int N,int K,QuantParams qp){
    for(int i=0;i<M;++i)for(int j=0;j<N;++j){
        int32_t acc=0;
        for(int k=0;k<K;++k) acc+=(int32_t)A[i*K+k]*(int32_t)B[k*N+j];
        int64_t scaled=(int64_t)acc*qp.multiplier;
        int64_t ro=(1LL<<(qp.shift-1));
        int32_t res=(int32_t)((scaled+ro)>>qp.shift);
        C[i*N+j]=(int8_t)clamp(res+qp.zero_point,-128,127);
    }
}

int main(){
    // dyadic accuracy test
    double maxrel=0;
    for(float s=1e-4f;s<10;s*=1.3f){
        QuantParams q=compute_dyadic_scale(s);
        // reconstruct scale = M * 2^-shift
        double recon=(double)q.multiplier*pow(2.0,-q.shift);
        double rel=fabs(recon-s)/s;
        if(rel>maxrel)maxrel=rel;
    }
    printf("DYADIC max relative error over scales: %.3e\n",maxrel);

    // speed test
    int M=256,N=256,K=256;
    int8_t*A=(int8_t*)malloc(M*K),*B=(int8_t*)malloc(K*N),*C=(int8_t*)malloc(M*N);
    for(int i=0;i<M*K;i++)A[i]=(i%255)-128;
    for(int i=0;i<K*N;i++)B[i]=(i%255)-128;
    QuantParams qp=compute_dyadic_scale(0.003f);
    // warm
    fused_int8_gemm_tile(A,B,C,M,N,K,qp);
    int reps=50;
    auto t0=high_resolution_clock::now();
    for(int r=0;r<reps;r++)fused_int8_gemm_tile(A,B,C,M,N,K,qp);
    auto t1=high_resolution_clock::now();
    double ms=duration_cast<microseconds>(t1-t0).count()/1000.0/reps;
    double gops=2.0*M*N*K/1e9/(ms/1000.0);
    printf("NAIVE int8 gemm 256^3: %.3f ms/call, %.2f GOP/s\n",ms,gops);
    return 0;
}
