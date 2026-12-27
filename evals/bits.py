import numpy as np, struct

def fp16_bits(x):
    h=np.float16(x).view(np.uint16)
    b=format(int(h),'016b')
    return f"0x{int(h):04X}  {b[0]} {b[1:6]} {b[6:]}  (s exp mant)"
print("== FP16 bit patterns (1 sign,5 exp bias15,10 mant) ==")
for v in [0.5,3.0,6.0]:
    print(f"  {v:>4} = {fp16_bits(v)}")

print("\n== INT8 quantize, scale s=0.03 ==")
s=0.03
for v in [0.5,3.0]:
    q=int(round(v/s)); print(f"  {v} -> round({v}/{s})={q} = {format(q & 0xff,'08b')} ({q})")
q1,q2=int(round(0.5/s)),int(round(3.0/s))
acc=q1*q2
print(f"  INT8*INT8->INT32 acc = {q1}*{q2} = {acc} = {format(acc,'032b')}")
print(f"  real check: acc*s*s = {acc*s*s:.4f}  (true 0.5*3.0=1.5)")

print("\n== Dyadic requant (gemmlowp): scale_comb=0.015, acc=1700 ==")
sc=0.015
m,e=np.frexp(sc)                       # sc = m * 2^e, m in [0.5,1)
M=int(round(m*(1<<31))); shift=31-e
print(f"  frexp: significand={m:.6f}, exp={e}  -> M={M} (0x{M:08X}), shift={shift}")
scaled=1700*M
ro=1<<(shift-1)
res=(scaled+ro)>>shift
print(f"  scaled=1700*M={scaled}")
print(f"  (scaled + {ro}) >> {shift} = {res}")
print(f"  float check: 1700*0.015 = {1700*0.015}  -> rounds to {res}")

print("\n== Conv+Bias+ReLU memory traffic, tensor 80x80x256 FP16 ==")
bytes_=80*80*256*2
print(f"  one tensor = 80*80*256*2 = {bytes_} bytes = {bytes_/1e6:.2f} MB")
print(f"  ORT 3 ops: bias(read+write)+relu(read+write) extra = 4 x = {4*bytes_/1e6:.2f} MB DRAM")
print(f"  TRT fused: bias+relu in-register before single write = 0 extra MB")

print("\n== Entropy/KL calibrator picking threshold T (heavy-tail) ==")
rng=np.random.default_rng(0)
a=np.abs(rng.standard_normal(100000))*0.5; a[::3000]*=40
hist,edges=np.histogram(a,bins=2048,range=(0,a.max()))
P=hist/hist.sum()
def kl_for_T(T):
    # clip distribution at T, quantize to 128 int8 levels, compute KL(P||Q)
    nb=np.searchsorted(edges,T)
    if nb<128: return 1e9
    ref=hist[:nb].astype(float).copy(); ref[-1]+=hist[nb:].sum()  # dump outliers in last bin
    ref/=ref.sum()
    # quantize ref into 128 bins -> expand back
    q=np.zeros_like(ref)
    step=nb/128
    for i in range(128):
        lo,hi=int(i*step),int((i+1)*step)
        seg=ref[lo:hi]; 
        if seg.sum()>0: q[lo:hi]=seg.sum()/max((seg>0).sum(),1)*(seg>0)
    q=np.where(q==0,1e-12,q); r=np.where(ref==0,1e-12,ref)
    return float((r*np.log2(r/q)).sum())
Ts=np.percentile(a,[99.0,99.9,99.99,100.0])
for T in Ts:
    print(f"  T={T:6.3f} (p{100*np.mean(a<=T):.2f})  KL={kl_for_T(T):.4f} bits  scale=T/127={T/127:.5f}")
best=min(Ts,key=kl_for_T)
print(f"  -> entropy calibrator picks T={best:.3f} (lowest KL), NOT the raw max")
