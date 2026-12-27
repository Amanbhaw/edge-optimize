#include <stdio.h>
void ft(const float g[3],float u[4]){u[0]=g[0];u[1]=0.5f*(g[0]+g[1]+g[2]);u[2]=0.5f*(g[0]-g[1]+g[2]);u[3]=g[2];}
void ev(const float d[4],const float u[4],float y[2]){float v0=d[0]-d[2],v1=d[1]+d[2],v2=d[2]-d[1],v3=d[1]-d[3];
  float m0=u[0]*v0,m1=u[1]*v1,m2=u[2]*v2,m3=u[3]*v3;y[0]=m0+m1+m2;y[1]=m1-m2-m3;}
int main(void){float g[3]={2,1,3},d[4]={1,2,3,4},u[4],y[2];ft(g,u);ev(d,u,y);
  printf("Winograd: y0=%.1f y1=%.1f (expect 13, 19)\n",y[0],y[1]);return 0;}
