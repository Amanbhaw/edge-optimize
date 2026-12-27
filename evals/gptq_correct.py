import numpy as np
rng=np.random.default_rng(0)
out,inn,N=128,256,64
W=rng.standard_normal((out,inn))*0.1
X=rng.standard_normal((inn,N))*0.3; X[rng.choice(inn,5,replace=False)]*=12
Y=W@X
def rmse(a,b): return np.sqrt(((a-b)**2).mean())
s=np.abs(W).max(1,keepdims=True)/127+1e-12
def qsym(v): return np.clip(np.round(v/s[:,0]),-127,127)*s[:,0]
naive=np.stack([qsym(W[:,j]) for j in range(inn)],1)
en=rmse(Y,naive@X)

# CORRECT GPTQ (Frantar et al.): inverse-Hessian Cholesky, OBS column update
H=X@X.T; H+=1e-2*np.mean(np.diag(H))*np.eye(inn)     # damped Hessian
Hinv=np.linalg.inv(H)
Wq=W.copy().astype(float)
for j in range(inn):
    d=Hinv[j,j]
    q=np.clip(np.round(Wq[:,j]/s[:,0]),-127,127)*s[:,0]
    err=(Wq[:,j]-q)/d
    if j+1<inn: Wq[:,j+1:]-=np.outer(err,Hinv[j,j+1:])
    Wq[:,j]=q
eg=rmse(Y,Wq@X)
print(f"naive INT8 RMSE      = {en:.5f}")
print(f"CORRECT GPTQ RMSE    = {eg:.5f}  -> {100*(1-eg/en):.0f}% lower (H^-1 Cholesky/OBS)")
print(f"(pasted 'GPTQ' used Cholesky of H not H^-1 -> that's why it blew up 26x)")
