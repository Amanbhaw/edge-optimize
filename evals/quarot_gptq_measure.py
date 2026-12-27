import numpy as np
rng=np.random.default_rng(0)

# ---------- 1. HADAMARD / QuaRot outlier rotation ----------
def hadamard(n):
    H=np.array([[1.0]]); 
    while H.shape[0]<n: H=np.block([[H,H],[H,-H]])
    return H/np.sqrt(n)
# verify the pasted numerical example x=[16,0,0,0]
H4=hadamard(4); print("Hadamard check (H4 x), x=[16,0,0,0]:", (H4@np.array([16,0,0,0.])).round(1), "(expect 8,8,8,8)")

def q_int8_pertensor(a):
    s=np.abs(a).max()/127.0+1e-12; return np.round(a/s)*s
def q_int8_perrow(W):
    s=np.abs(W).max(1,keepdims=True)/127.0+1e-12; return np.round(W/s)*s

out,inn=128,256                      # in-dim power of 2 for Hadamard
W=rng.standard_normal((out,inn)).astype(np.float64)*0.1
x=rng.standard_normal(inn)*0.3
# inject extreme activation outliers (QuaRot's target): a few channels 12x
x[rng.choice(inn,5,replace=False)]*=12
y=W@x                                # FP reference

# naive INT8: quant W (per-row) and x (per-tensor), compute
yn=q_int8_perrow(W)@q_int8_pertensor(x)
# QuaRot: rotate x'=Hx, W'=W H^T  (output identical in FP). then quant both.
H=hadamard(inn)
xr=H@x; Wr=W@H.T
yr=q_int8_perrow(Wr)@q_int8_pertensor(xr)
def rmse(a,b): return np.sqrt(((a-b)**2).mean())
print(f"\n[QuaRot] W@x INT8 error: naive RMSE={rmse(y,yn):.5f}  |  Hadamard-rotated RMSE={rmse(y,yr):.5f}  -> {100*(1-rmse(y,yr)/rmse(y,yn)):.0f}% lower")

# ---------- 2. TRUE GPTQ (Cholesky H^-1) vs naive vs diagonal ----------
N=64; X=rng.standard_normal((inn,N))*0.3
X[rng.choice(inn,5,replace=False)]*=12       # correlated outliers
Y=W@X
def q_int8_sym(v,s): return np.clip(np.round(v/s),-127,127)*s
def naive_int8(Wm):
    s=np.abs(Wm).max(1,keepdims=True)/127+1e-12; return q_int8_sym(Wm,s)
# proper GPTQ: H=XX^T+lamI, Cholesky, column error-feedback via U
def gptq(Wm):
    K=inn; H=X@X.T+1e-2*np.eye(K); U=np.linalg.cholesky(H).T   # upper
    Wq=Wm.copy().astype(np.float64)
    s=np.abs(Wm).max(1,keepdims=True)/127+1e-12
    for j in range(K):
        q=np.clip(np.round(Wq[:,j]/s[:,0]),-127,127)*s[:,0]
        err=(Wq[:,j]-q)/U[j,j]
        Wq[:,j]=q
        if j+1<K: Wq[:,j+1:]-=np.outer(err,U[j,j+1:])
    return Wq
en=rmse(Y, naive_int8(W)@X); eg=rmse(Y, gptq(W)@X)
print(f"[GPTQ]  INT8 W@X error: naive RMSE={en:.5f}  |  true-Cholesky-GPTQ RMSE={eg:.5f}  -> {100*(1-eg/en):.0f}% lower")
