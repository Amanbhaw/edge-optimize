/* Unified Allocation-Free C Image Preprocessor (-std=c11, dst<=2048) */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#define CV_COEF_BITS  11
#define CV_COEF_SCALE 2048
#define PIL_PREC_BITS 22
#define PIL_PREC_HALF (1LL << (PIL_PREC_BITS - 1))

typedef struct { float scale; float pad_x; float pad_y; } LetterboxMeta;

static inline uint8_t clip_u8_32(int32_t v){ return (uint8_t)((uint32_t)v<=255u?v:(v<0?0:255)); }
static inline uint8_t clip_u8_64(int64_t v){ return (uint8_t)((uint64_t)v<=255ULL?v:(v<0?0:255)); }
static inline int16_t sat_i16(int32_t v){ return (int16_t)(v<-32768?-32768:(v>32767?32767:v)); }
static inline int16_t mulhi_epi16_exact(int16_t a,int16_t b){ return (int16_t)(((int32_t)a*(int32_t)b)>>16); }
static inline int16_t adds_epi16_exact(int16_t a,int16_t b){ return sat_i16((int32_t)a+(int32_t)b); }

/* neon_full32: on aarch64 pick 0=mainline NEON (>>4 then vqrshrn,18) or 1=Tegra Carotene (full int32 >>22).
 * On x86 the flag is ignored (AVX2 mulhi path). Choose the matching mode on the Orin via the verify script. */
static inline uint8_t vresize_cv2_simd_u8(int32_t h0,int32_t h1,int16_t B0,int16_t B1,int neon_full32){
#if defined(__aarch64__) || defined(__ARM_NEON)
    if(neon_full32){ /* full-int32, single rounding >>22 (int64 acc, max 4,280,287,232) */
        int64_t acc=(int64_t)h0*(int64_t)B0+(int64_t)h1*(int64_t)B1;
        return clip_u8_64((acc+(1LL<<21))>>22);
    }
    int16_t x0=sat_i16(h0>>4),x1=sat_i16(h1>>4);   /* >>4 then vqrshrn(,18); max acc 67,008,512 */
    int32_t acc=(int32_t)x0*(int32_t)B0+(int32_t)x1*(int32_t)B1;
    return clip_u8_32((acc+(1<<17))>>18);
#else
    (void)neon_full32; int16_t x0=sat_i16(h0>>4),x1=sat_i16(h1>>4);
    int16_t y=(int16_t)(mulhi_epi16_exact(x0,B0)+mulhi_epi16_exact(x1,B1));
    int16_t res=(int16_t)(adds_epi16_exact(y,2)>>2);
    return clip_u8_32((int32_t)res);
#endif
}

static void build_cv2_tabs(int src_offset,int src_len,int dst_len,
    int32_t* restrict idx0,int32_t* restrict idx1,int16_t* restrict w0,int16_t* restrict w1){
    const float scale=(float)src_len/(float)dst_len;
    for(int i=0;i<dst_len;++i){
        float fx=(float)(((double)i+0.5)*(double)scale-0.5);
        int sx=(int)floorf(fx); fx-=(float)sx;
        if(sx<0){sx=0;fx=0.0f;} else if(sx>=src_len-1){sx=src_len-1;fx=0.0f;}
        w1[i]=sat_i16((int32_t)lrintf(fx*(float)CV_COEF_SCALE));
        w0[i]=sat_i16((int32_t)lrintf((1.0f-fx)*(float)CV_COEF_SCALE));
        idx0[i]=src_offset+sx; idx1[i]=src_offset+((sx+1<src_len)?(sx+1):(src_len-1));
    }
}

static int resize_cv2_window_chw(
    const uint8_t* restrict frame_bgr,int frame_h,int frame_w,
    int x1,int y1,int crop_w,int crop_h,
    float* restrict dst_chw,int dst_h,int dst_w,
    int off_y,int off_x,int inner_h,int inner_w,
    const float alpha_rgb[3],const float beta_rgb[3],int neon_full32){
    if(inner_w>2048||inner_h>2048||inner_w<=0||inner_h<=0) return -1;
    int32_t x0_tab[2048],x1_tab[2048],y0_tab[2048],y1_tab[2048];
    int16_t wx0_tab[2048],wx1_tab[2048],wy0_tab[2048],wy1_tab[2048];
    build_cv2_tabs(x1,crop_w,inner_w,x0_tab,x1_tab,wx0_tab,wx1_tab);
    build_cv2_tabs(y1,crop_h,inner_h,y0_tab,y1_tab,wy0_tab,wy1_tab);
    int32_t hbuf0[2048*3],hbuf1[2048*3]; int cached_sy0=-1,cached_sy1=-1;
    const size_t plane=(size_t)dst_h*(size_t)dst_w;
    float* restrict out_r=dst_chw,*restrict out_g=dst_chw+plane,*restrict out_b=dst_chw+2*plane;
    const float aR=alpha_rgb[0],bR=beta_rgb[0],aG=alpha_rgb[1],bG=beta_rgb[1],aB=alpha_rgb[2],bB=beta_rgb[2];
    for(int dy=0;dy<inner_h;++dy){
        int sy0=y0_tab[dy],sy1=y1_tab[dy]; int16_t B0=wy0_tab[dy],B1=wy1_tab[dy];
        if(sy0==cached_sy1&&sy0!=cached_sy0){ for(int i=0;i<inner_w*3;++i) hbuf0[i]=hbuf1[i]; cached_sy0=sy0; }
        if(sy0!=cached_sy0){ const uint8_t* s=frame_bgr+(size_t)sy0*frame_w*3;
            for(int dx=0;dx<inner_w;++dx){ const uint8_t*p0=s+x0_tab[dx]*3,*p1=s+x1_tab[dx]*3;
                int32_t w0=wx0_tab[dx],w1=wx1_tab[dx];
                hbuf0[dx*3+0]=(int32_t)p0[0]*w0+(int32_t)p1[0]*w1;
                hbuf0[dx*3+1]=(int32_t)p0[1]*w0+(int32_t)p1[1]*w1;
                hbuf0[dx*3+2]=(int32_t)p0[2]*w0+(int32_t)p1[2]*w1;} cached_sy0=sy0; }
        if(sy1!=cached_sy1){ const uint8_t* s=frame_bgr+(size_t)sy1*frame_w*3;
            for(int dx=0;dx<inner_w;++dx){ const uint8_t*p0=s+x0_tab[dx]*3,*p1=s+x1_tab[dx]*3;
                int32_t w0=wx0_tab[dx],w1=wx1_tab[dx];
                hbuf1[dx*3+0]=(int32_t)p0[0]*w0+(int32_t)p1[0]*w1;
                hbuf1[dx*3+1]=(int32_t)p0[1]*w0+(int32_t)p1[1]*w1;
                hbuf1[dx*3+2]=(int32_t)p0[2]*w0+(int32_t)p1[2]*w1;} cached_sy1=sy1; }
        size_t row_off=(size_t)(off_y+dy)*(size_t)dst_w+(size_t)off_x;
        for(int dx=0;dx<inner_w;++dx){
            uint8_t u_b=vresize_cv2_simd_u8(hbuf0[dx*3+0],hbuf1[dx*3+0],B0,B1,neon_full32);
            uint8_t u_g=vresize_cv2_simd_u8(hbuf0[dx*3+1],hbuf1[dx*3+1],B0,B1,neon_full32);
            uint8_t u_r=vresize_cv2_simd_u8(hbuf0[dx*3+2],hbuf1[dx*3+2],B0,B1,neon_full32);
            size_t idx=row_off+(size_t)dx;
            out_r[idx]=(float)u_r*aR+bR; out_g[idx]=(float)u_g*aG+bG; out_b[idx]=(float)u_b*aB+bB;
        }
    }
    return 0;
}

/* plain cv2 stretch (full window) — for ReID/OSNet, NOT letterbox */
int prep_one_cv2_stretch(
    const uint8_t* restrict frame_bgr,int frame_h,int frame_w,
    int x1,int y1,int x2,int y2,
    float* restrict dst_chw,int dst_h,int dst_w,
    const float alpha_rgb[3],const float beta_rgb[3]){
    if(x1<0)x1=0; if(y1<0)y1=0; if(x2>frame_w)x2=frame_w; if(y2>frame_h)y2=frame_h;
    int cw=x2-x1,ch=y2-y1; const size_t plane=(size_t)dst_h*dst_w;
    if(cw<=0||ch<=0){ for(size_t i=0;i<3*plane;++i) dst_chw[i]=0.0f; return 0; }
    return resize_cv2_window_chw(frame_bgr,frame_h,frame_w,x1,y1,cw,ch,dst_chw,dst_h,dst_w,0,0,dst_h,dst_w,alpha_rgb,beta_rgb,0);
}

/* Orin-only variant: Tegra Carotene full-int32 >>22 reduction (for cv2 parity when CAROTENE: YES). */
int prep_one_cv2_stretch_full32(
    const uint8_t* restrict frame_bgr,int frame_h,int frame_w,
    int x1,int y1,int x2,int y2,
    float* restrict dst_chw,int dst_h,int dst_w,
    const float alpha_rgb[3],const float beta_rgb[3]){
    if(x1<0)x1=0; if(y1<0)y1=0; if(x2>frame_w)x2=frame_w; if(y2>frame_h)y2=frame_h;
    int cw=x2-x1,ch=y2-y1; const size_t plane=(size_t)dst_h*dst_w;
    if(cw<=0||ch<=0){ for(size_t i=0;i<3*plane;++i) dst_chw[i]=0.0f; return 0; }
    return resize_cv2_window_chw(frame_bgr,frame_h,frame_w,x1,y1,cw,ch,dst_chw,dst_h,dst_w,0,0,dst_h,dst_w,alpha_rgb,beta_rgb,1);
}

int prep_one_letterbox_cv2(
    const uint8_t* restrict frame_bgr,int frame_h,int frame_w,
    int x1,int y1,int x2,int y2,
    float* restrict dst_chw,int dst_h,int dst_w,uint8_t pad_u8,
    const float alpha_rgb[3],const float beta_rgb[3],LetterboxMeta* meta_out){
    if(dst_w>2048||dst_h>2048) return -1;
    if(x1<0)x1=0; if(y1<0)y1=0; if(x2>frame_w)x2=frame_w; if(y2>frame_h)y2=frame_h;
    int crop_w=x2-x1,crop_h=y2-y1; const size_t plane=(size_t)dst_h*(size_t)dst_w;
    const float pad_r=(float)pad_u8*alpha_rgb[0]+beta_rgb[0];
    const float pad_g=(float)pad_u8*alpha_rgb[1]+beta_rgb[1];
    const float pad_b=(float)pad_u8*alpha_rgb[2]+beta_rgb[2];
    for(size_t i=0;i<plane;++i){ dst_chw[i]=pad_r; dst_chw[plane+i]=pad_g; dst_chw[2*plane+i]=pad_b; }
    if(crop_w<=0||crop_h<=0){ if(meta_out){meta_out->scale=1.0f;meta_out->pad_x=0.0f;meta_out->pad_y=0.0f;} return 0; }
    float scale=fminf((float)dst_h/(float)crop_h,(float)dst_w/(float)crop_w);
    int new_w=(int)lrintf((float)crop_w*scale),new_h=(int)lrintf((float)crop_h*scale);
    if(new_w>dst_w)new_w=dst_w; if(new_h>dst_h)new_h=dst_h;
    int pad_x=(dst_w-new_w)/2,pad_y=(dst_h-new_h)/2;
    if(meta_out){ meta_out->scale=scale; meta_out->pad_x=(float)pad_x; meta_out->pad_y=(float)pad_y; }
    return resize_cv2_window_chw(frame_bgr,frame_h,frame_w,x1,y1,crop_w,crop_h,dst_chw,dst_h,dst_w,pad_y,pad_x,new_h,new_w,alpha_rgb,beta_rgb,0);
}

/* Exact-mode: normalize + NCHW pack from a pre-resized uint8 RGB batch (bit-exact) */
void norm_pack_rgb_u8_to_nchw(
    const uint8_t* restrict batch_rgb_hwc, int batch, int h, int w,
    float* restrict dst_nchw, const float alpha_rgb[3], const float beta_rgb[3]){
    const size_t plane=(size_t)h*(size_t)w;
    const float aR=alpha_rgb[0],bR=beta_rgb[0],aG=alpha_rgb[1],bG=beta_rgb[1],aB=alpha_rgb[2],bB=beta_rgb[2];
    for(int n=0;n<batch;++n){ const uint8_t* src=batch_rgb_hwc+(size_t)n*3*plane;
        float* out_r=dst_nchw+(size_t)n*3*plane; float* out_g=out_r+plane; float* out_b=out_g+plane;
        for(size_t i=0;i<plane;++i){ out_r[i]=(float)src[i*3+0]*aR+bR; out_g[i]=(float)src[i*3+1]*aG+bG; out_b[i]=(float)src[i*3+2]*aB+bB; } }
}

int prep_one_pil_exact(
    const uint8_t* restrict frame_bgr,int frame_h,int frame_w,
    int x1,int y1,int x2,int y2,int antialias,float crop_pct,
    float* restrict dst_chw,int dst_h,int dst_w,
    uint8_t* restrict scratch_u8,int32_t* restrict weight_scratch,
    const float alpha_rgb[3],const float beta_rgb[3]){
    if(dst_w>2048||dst_h>2048) return -1;
    if(x1<0)x1=0; if(y1<0)y1=0; if(x2>frame_w)x2=frame_w; if(y2>frame_h)y2=frame_h;
    int crop_w=x2-x1,crop_h=y2-y1; const size_t plane=(size_t)dst_h*(size_t)dst_w;
    if(crop_w<=0||crop_h<=0){ for(size_t i=0;i<3*plane;++i) dst_chw[i]=0.0f; return 0; }
    float pct=(crop_pct>0.05f&&crop_pct<=1.0f)?crop_pct:1.0f;
    int res_w=(pct<0.9999f)?(int)lrintf((float)dst_w/pct):dst_w;
    int res_h=(pct<0.9999f)?(int)lrintf((float)dst_h/pct):dst_h;
    if(res_w>2048||res_h>2048) return -1;
    int off_x=(res_w-dst_w)/2,off_y=(res_h-dst_h)/2;
    const double scale_x=(double)crop_w/(double)res_w;
    const double fscale_x=(antialias&&scale_x>1.0)?scale_x:1.0;
    const double supp_x=1.0*fscale_x;
    if((int)ceil(supp_x)*2+1>64) return -2;
    int32_t xmin_x[2048],count_x[2048]; int32_t* kx_base=weight_scratch; double w_tmp[64];
    for(int dx=0;dx<res_w;++dx){
        double center=((double)dx+0.5)*scale_x;
        int xmin=(int)(center-supp_x+0.5); if(xmin<0)xmin=0;
        int xmax=(int)(center+supp_x+0.5); if(xmax>crop_w)xmax=crop_w;
        int cnt=xmax-xmin; xmin_x[dx]=xmin; count_x[dx]=cnt;
        double ww=0.0;
        for(int k=0;k<cnt;++k){ double dist=fabs(((double)(xmin+k)-center+0.5)/fscale_x);
            double w=(dist<1.0)?(1.0-dist):0.0; w_tmp[k]=w; ww+=w; }
        int32_t* k_int=kx_base+dx*64;
        for(int k=0;k<cnt;++k){ double nw=(ww>0.0)?(w_tmp[k]/ww):0.0; k_int[k]=(int32_t)llround(nw*(double)(1<<PIL_PREC_BITS)); }
    }
    for(int sy=0;sy<crop_h;++sy){
        const uint8_t* srow=frame_bgr+((size_t)(y1+sy)*(size_t)frame_w+(size_t)x1)*3;
        uint8_t* drow=scratch_u8+(size_t)sy*(size_t)res_w*3;
        for(int dx=0;dx<res_w;++dx){
            int xmin=xmin_x[dx],cnt=count_x[dx]; const int32_t* k_int=kx_base+dx*64;
            int64_t sb=PIL_PREC_HALF,sg=PIL_PREC_HALF,sr=PIL_PREC_HALF;
            for(int k=0;k<cnt;++k){ const uint8_t* p=srow+(xmin+k)*3; int64_t w=k_int[k];
                sb+=(int64_t)p[0]*w; sg+=(int64_t)p[1]*w; sr+=(int64_t)p[2]*w; }
            drow[dx*3+0]=clip_u8_64(sb>>PIL_PREC_BITS); drow[dx*3+1]=clip_u8_64(sg>>PIL_PREC_BITS); drow[dx*3+2]=clip_u8_64(sr>>PIL_PREC_BITS);
        }
    }
    const double scale_y=(double)crop_h/(double)res_h;
    const double fscale_y=(antialias&&scale_y>1.0)?scale_y:1.0;
    const double supp_y=1.0*fscale_y;
    if((int)ceil(supp_y)*2+1>64) return -2;
    float* restrict out_r=dst_chw,*restrict out_g=dst_chw+plane,*restrict out_b=dst_chw+2*plane;
    const float aR=alpha_rgb[0],bR=beta_rgb[0],aG=alpha_rgb[1],bG=beta_rgb[1],aB=alpha_rgb[2],bB=beta_rgb[2];
    for(int dy=0;dy<dst_h;++dy){
        int ry=off_y+dy; double center=((double)ry+0.5)*scale_y;
        int ymin=(int)(center-supp_y+0.5); if(ymin<0)ymin=0;
        int ymax=(int)(center+supp_y+0.5); if(ymax>crop_h)ymax=crop_h;
        int cnt=ymax-ymin; double ww=0.0;
        for(int k=0;k<cnt;++k){ double dist=fabs(((double)(ymin+k)-center+0.5)/fscale_y);
            double w=(dist<1.0)?(1.0-dist):0.0; w_tmp[k]=w; ww+=w; }
        int32_t ky_int[64];
        for(int k=0;k<cnt;++k){ double nw=(ww>0.0)?(w_tmp[k]/ww):0.0; ky_int[k]=(int32_t)llround(nw*(double)(1<<PIL_PREC_BITS)); }
        size_t row_off=(size_t)dy*(size_t)dst_w;
        for(int dx=0;dx<dst_w;++dx){
            int rx=off_x+dx; int64_t sb=PIL_PREC_HALF,sg=PIL_PREC_HALF,sr=PIL_PREC_HALF;
            for(int k=0;k<cnt;++k){ const uint8_t* p=scratch_u8+((size_t)(ymin+k)*(size_t)res_w+(size_t)rx)*3;
                int64_t w=ky_int[k]; sb+=(int64_t)p[0]*w; sg+=(int64_t)p[1]*w; sr+=(int64_t)p[2]*w; }
            uint8_t u_b=clip_u8_64(sb>>PIL_PREC_BITS),u_g=clip_u8_64(sg>>PIL_PREC_BITS),u_r=clip_u8_64(sr>>PIL_PREC_BITS);
            size_t idx=row_off+(size_t)dx;
            out_r[idx]=(float)u_r*aR+bR; out_g[idx]=(float)u_g*aG+bG; out_b[idx]=(float)u_b*aB+bB;
        }
    }
    return 0;
}
