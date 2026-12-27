#include <cstdint>
#include <cstdio>
struct ED{uint64_t magic;int shift;};
ED make_ed(uint32_t d){int s=0;while((1ULL<<s)<d)s++;uint64_t m=((1ULL<<(32+s))+d-1)/d;return {m,32+s};}
inline uint32_t fdiv(uint32_t n,ED e){return (uint32_t)(((uint64_t)n*e.magic)>>e.shift);}
void test_full(uint32_t d){
  ED e=make_ed(d); uint64_t mis=0; uint32_t firstbad=0; int fb=0;
  uint64_t x=0; for(;x<=0xFFFFFFFFULL;x++){uint32_t xx=(uint32_t)x;
    if(fdiv(xx,e)!=xx/d){mis++;if(!fb){firstbad=xx;fb=1;}}}
  printf("d=%-5u FULL uint32 (4.29B): mismatches=%llu %s",d,(unsigned long long)mis,
    mis?"":"(exact)\n");
  if(mis)printf("  first bad x=%u: magic=%u vs true=%u\n",firstbad,fdiv(firstbad,e),firstbad/d);
}
int main(){ test_full(200); test_full(7); test_full(3); test_full(641); return 0; }
