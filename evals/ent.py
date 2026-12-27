import numpy as np, glob, os
try: from PIL import Image; HAVE_PIL=True
except Exception: HAVE_PIL=False

def entropy_bits(x, bins=2048):
    x=np.abs(np.asarray(x,dtype=np.float64).ravel())
    if x.size==0: return 0.0
    mx=x.max()
    if mx<=0: return 0.0
    h,_=np.histogram(x, bins=bins, range=(0,mx))
    p=h[h>0].astype(np.float64)/h.sum()
    return float(-(p*np.log2(p)).sum())

# real images -> normalized [0,1] CHW like a calib frame
imgs=sorted(glob.glob("/home/aman/_datasets/coco128/images/train2017/*.jpg"))[:30]
reals=[]
if HAVE_PIL and imgs:
    for p in imgs:
        im=Image.open(p).convert("RGB").resize((320,320))
        a=np.asarray(im,dtype=np.float32)/255.0
        reals.append(a.transpose(2,0,1)[None])
if reals:
    re=[entropy_bits(x) for x in reals]
    print(f"REAL coco128 frames (n={len(re)}): entropy {np.mean(re):.2f} bits  (min {min(re):.2f}, max {max(re):.2f})")
else:
    print("no PIL/images; skipping real")

# random noise variants a user might accidentally pass
unif=[np.random.rand(1,3,320,320).astype(np.float32) for _ in range(10)]
gaus=[np.abs(np.random.randn(1,3,320,320)).astype(np.float32) for _ in range(10)]
print(f"UNIFORM [0,1] noise : entropy {np.mean([entropy_bits(x) for x in unif]):.2f} bits")
print(f"GAUSSIAN |randn|    : entropy {np.mean([entropy_bits(x) for x in gaus]):.2f} bits")
print(f"constant/zeros      : entropy {entropy_bits(np.zeros((1,3,320,320),np.float32)):.2f} bits")
