import numpy as np
rng=np.random.default_rng(0)

# A linear layer: y = W @ x ; W (out,in), activations X (in, N)
out,inn,N,G=256,512,64,128           # group size 128 (GPTQ/AWQ standard)
W=rng.standard_normal((out,inn)).astype(np.float32)*0.1
# activations: a FEW channels are large-magnitude (salient) -- real LLMs have this
act_scale=np.ones(inn,np.float32); salient=rng.choice(inn,inn//50,replace=False); act_scale[salient]=12.0
X=(rng.standard_normal((inn,N)).astype(np.float32))*act_scale[:,None]
Y=W@X                                 # FP32 reference output

def quant_int4_group(Wm, g=G):
    # symmetric INT4 per-group: q in [-8,7], scale per (row,group)
    Wq=np.empty_like(Wm); 
    for s in range(0,Wm.shape[1],g):
        blk=Wm[:,s:s+g]; mx=np.abs(blk).max(axis=1,keepdims=True)+1e-8
        scale=mx/7.0
        q=np.clip(np.round(blk/scale),-8,7)
        Wq[:,s:s+g]=q*scale
    return Wq
def err(Wq): 
    Yq=Wq@X; return float(np.sqrt(((Y-Yq)**2).mean())), float(np.sum(Y*Yq)/(np.linalg.norm(Y)*np.linalg.norm(Yq)))

# 1) NAIVE INT4 group
rmse0,cos0=err(quant_int4_group(W))
print(f"1) INT4 group-128 NAIVE      : RMSE={rmse0:.4f}  cos={cos0:.5f}")

# 2) AWQ: scale salient channels UP before quant (protect them), fold 1/s into activation
# s_j = (mean|x_j|)^alpha ; grid search alpha (AWQ's actual method)
ax=np.abs(X).mean(axis=1)
best=None
for alpha in np.linspace(0,1,11):
    s=(ax**alpha); s/=s.mean()                  # per-input-channel scale
    Ws=W*s[None,:]                               # scale weights up on salient cols
    Wq=quant_int4_group(Ws)/s[None,:]            # quant, then fold back (activation absorbs s)
    r,c=err(Wq)
    if best is None or r<best[0]: best=(r,c,alpha)
print(f"2) INT4 + AWQ (scale protect): RMSE={best[0]:.4f}  cos={best[1]:.5f}  (alpha={best[2]:.1f})")

# 3) GPTQ-style error feedback: quantize columns L->R, push residual error into remaining cols
#    (OBQ core idea; diagonal-Hessian simplified using activation energy)
H=np.sum(X**2,axis=1)+1e-6                        # per-input-channel activation energy (diag Hessian)
Wf=W.copy().astype(np.float64)
for s in range(0,inn,G):
    e=s+G; blk=Wf[:,s:e].copy()
    mx=np.abs(blk).max(axis=1,keepdims=True)+1e-8; scale=mx/7.0
    for j in range(blk.shape[1]):                 # quantize col-by-col, feed error forward
        col=blk[:,j:j+1]
        q=np.clip(np.round(col/scale),-8,7)*scale
        errc=(col-q)                              # residual
        if j+1<blk.shape[1]:                      # distribute residual into remaining cols weighted by H
            w=H[s+j+1:e]; w=w/w.sum() if w.sum()>0 else w
            blk[:,j+1:]+=errc*w[None,:]
        blk[:,j:j+1]=q
    Wf[:,s:e]=blk
rmseg,cosg=err(Wf.astype(np.float32))
print(f"3) INT4 + GPTQ-style feedback: RMSE={rmseg:.4f}  cos={cosg:.5f}")
print(f"\n   improvement vs naive: AWQ {100*(1-best[0]/rmse0):.0f}% lower RMSE | GPTQ {100*(1-rmseg/rmse0):.0f}% lower")
