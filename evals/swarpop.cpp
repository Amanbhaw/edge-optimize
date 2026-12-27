#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <random>
size_t swar_nz(const int8_t*d,size_t len){size_t nz=0,i=0;const uint64_t*w=(const uint64_t*)d;size_t nw=len/8;
  for(;i<nw;++i){uint64_t x=w[i];
    uint64_t any=(x|((x&0x7F7F7F7F7F7F7F7FULL)+0x7F7F7F7F7F7F7F7FULL))&0x8080808080808080ULL;
    nz+=__builtin_popcountll(any);}
  for(size_t j=nw*8;j<len;++j)if(d[j]!=0)nz++; return nz;}
int main(){
  std::mt19937 g(1); size_t len=100000; int8_t*buf=new int8_t[len];
  // mostly zeros with some nonzeros (sparsity test)
  for(size_t i=0;i<len;i++) buf[i]= (g()%4==0)? (int8_t)(g()%255-128) : 0;
  size_t naive=0; for(size_t i=0;i<len;i++)if(buf[i]!=0)naive++;
  size_t swar=swar_nz(buf,len);
  printf("SWAR nonzero=%zu  naive=%zu  %s\n",swar,naive, swar==naive?"MATCH":"MISMATCH");
  // edge: byte 0x80 (=-128) is nonzero; verify
  int8_t e[8]={0,-128,0,0,0,0,0,0}; printf("edge [0,-128,0..]: swar=%zu (should be 1)\n",swar_nz(e,8));
  delete[]buf; return 0;
}
