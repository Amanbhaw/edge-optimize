#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
typedef struct{int s,e;size_t b,off;}TL;
size_t plan(TL*t,int n){size_t peak=0;for(int i=0;i<n;++i){size_t cand=0;int conf=1;
  while(conf){conf=0;for(int j=0;j<i;++j){int ov=!(t[i].e<t[j].s||t[i].s>t[j].e);
    if(ov){size_t js=t[j].off,je=js+t[j].b,ie=cand+t[i].b;
      if(!(ie<=js||cand>=je)){cand=(je+255)&~((size_t)255);conf=1;break;}}}}
  t[i].off=cand;size_t eb=cand+t[i].b;if(eb>peak)peak=eb;}return peak;}
int main(void){TL net[4]={{0,1,3276800,0},{1,2,3276800,0},{2,3,3276800,0},{3,4,3276800,0}};
  size_t p=plan(net,4);printf("Arena: naive %.2f MB -> planned peak %.2f MB\n",
    4.0*3276800/(1024*1024),(double)p/(1024*1024));return 0;}
