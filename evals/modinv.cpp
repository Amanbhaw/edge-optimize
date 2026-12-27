#include <cstdint>
#include <cstdio>
constexpr uint32_t modinv32(uint32_t d){uint32_t inv=d;inv*=2-d*inv;inv*=2-d*inv;inv*=2-d*inv;return inv;}
inline bool exact_div_200(uint32_t n,uint32_t&out){
  constexpr uint32_t INV25=modinv32(25); constexpr uint32_t MAXQ=0xFFFFFFFFU/25;
  if((n&7U)!=0)return false; uint32_t n8=n>>3; uint32_t q=n8*INV25; if(q>MAXQ)return false; out=q; return true;}
int main(){
  printf("inv(25)=%u  check 25*inv mod 2^32 = %u (should be 1)\n",modinv32(25),(uint32_t)(25u*modinv32(25)));
  uint64_t mis=0; uint32_t fb=0;int f=0;
  for(uint64_t x=0;x<=0xFFFFFFFFULL;++x){uint32_t u=(uint32_t)x,q=0;
    bool got=exact_div_200(u,q), ref=(u%200U)==0;
    if(got!=ref||(got&&q!=u/200U)){mis++;if(!f){fb=u;f=1;}}}
  printf("[FULL uint32 4.29B] d=200 exact-div mismatches = %llu %s\n",(unsigned long long)mis,mis?"":"(EXACT!)");
  if(mis)printf("  first bad x=%u\n",fb);
  return 0;
}
