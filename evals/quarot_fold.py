import numpy as np
rng=np.random.default_rng(0)
def hadamard(n):
    H=np.array([[1.0]])
    while H.shape[0]<n: H=np.block([[H,H],[H,-H]])
    return H/np.sqrt(n)

# Two adjacent linear layers, NO non-linearity between (e.g. V_proj -> Out_proj):
#   Y = (X W1) W2       ,  X:[N,d]  W1:[d,k]  W2:[k,d]
N,d,k=64,128,128
X=rng.standard_normal((N,d))*0.3
W1=rng.standard_normal((d,k))*0.1
W2=rng.standard_normal((k,d))*0.1
# inject outliers into the INTERMEDIATE activation (what QuaRot targets): make a few k-channels blow up
W1[:, rng.choice(k,4,replace=False)] *= 12
Yref=(X@W1)@W2

Q=hadamard(k)                      # orthogonal, QQ^T=I
W1f=W1@Q.T                         # fold: W1' = W1 Q^T
W2f=Q@W2                           # fold: W2' = Q W2
# (a) FP preservation:
Yfold=(X@W1f)@W2f
cos=np.sum(Yref*Yfold)/(np.linalg.norm(Yref)*np.linalg.norm(Yfold))
print(f"(a) FP32 preserved?  cosine(Yref, Yfold) = {cos:.8f}  (expect ~1.0)")

def rmse(a,b): return np.sqrt(((a-b)**2).mean())
# --- full INT8: quantize both weights (per-col) AND the intermediate activation (per-tensor) ---
def qrow(W):  s=np.abs(W).max(0,keepdims=True)/127+1e-12; return np.round(W/s)*s
def qten(a):  s=np.abs(a).max()/127+1e-12; return np.round(a/s)*s
# naive (no rotation)
H1=qten(X@qrow(W1)); Yn=H1@qrow(W2)
# QuaRot folded
H1f=qten(X@qrow(W1f)); Yq=H1f@qrow(W2f)
print(f"(b) INT8 full: naive RMSE={rmse(Yref,Yn):.5f}  QuaRot-fold RMSE={rmse(Yref,Yq):.5f}  -> {100*(1-rmse(Yref,Yq)/rmse(Yref,Yn)):.0f}% lower")

# --- weight-only INT4 (W4A16: activations FP, only weights quantized) ---
def q4col(W,G=128):
    Wq=np.empty_like(W)
    for g in range(0,W.shape[0],G):
        blk=W[g:g+G]; s=np.abs(blk).max(0,keepdims=True)/7+1e-12
        Wq[g:g+G]=np.clip(np.round(blk/s),-8,7)*s
    return Wq
Yn4=(X@q4col(W1))@q4col(W2)
Yq4=(X@q4col(W1f))@q4col(W2f)
print(f"(b) INT4 wt-only: naive RMSE={rmse(Yref,Yn4):.5f}  QuaRot-fold RMSE={rmse(Yref,Yq4):.5f}  -> {100*(1-rmse(Yref,Yq4)/rmse(Yref,Yn4)):.0f}% lower")
