import numpy as np
rng=np.random.default_rng(0)

# ===== 1. Conv+BatchNorm FOLDING (TRT does this at BUILD time -> BN vanishes) =====
# BN: y = gamma*(x-mu)/sqrt(var+eps) + beta  applied after conv  z = W*x + b
Cin,Cout,K=4,8,3; x=rng.standard_normal((1,Cin,10,10)).astype(np.float32)
W=rng.standard_normal((Cout,Cin,K,K)).astype(np.float32); b=rng.standard_normal(Cout).astype(np.float32)
g=rng.uniform(0.5,2,Cout).astype(np.float32); be=rng.standard_normal(Cout).astype(np.float32)
mu=rng.standard_normal(Cout).astype(np.float32); var=rng.uniform(0.5,2,Cout).astype(np.float32); eps=1e-5
def conv(x,W,b):
    import numpy as np
    out=np.zeros((1,W.shape[0],8,8),np.float32)
    for co in range(W.shape[0]):
        for i in range(8):
            for j in range(8):
                out[0,co,i,j]=b[co]+np.sum(x[0,:,i:i+3,j:j+3]*W[co])
    return out
# separate: conv then BN
z=conv(x,W,b); sep=g[None,:,None,None]*(z-mu[None,:,None,None])/np.sqrt(var+eps)[None,:,None,None]+be[None,:,None,None]
# FOLDED into conv weights (what TRT bakes in): W'=W*s, b'=(b-mu)*s+beta ; s=g/sqrt(var+eps)
s=g/np.sqrt(var+eps)
Wf=W*s[:,None,None,None]; bf=(b-mu)*s+be
fold=conv(x,Wf,bf)
print("1) Conv+BN fold: max|separate - folded| = %.2e  (BN disappears into weights, 0 runtime cost)"%np.abs(sep-fold).max())

# ===== 2. Winograd F(2,3): 1D conv, output 2, filter 3 =====
# naive: 2 outputs * 3 taps = 6 multiplies ; Winograd = 4 multiplies
d=rng.standard_normal(4).astype(np.float64)  # input tile (4)
gf=rng.standard_normal(3).astype(np.float64) # filter (3)
# naive conv (valid), outputs y0,y1
naive=np.array([d[0]*gf[0]+d[1]*gf[1]+d[2]*gf[2], d[1]*gf[0]+d[2]*gf[1]+d[3]*gf[2]])
# Winograd F(2,3): m1..m4 = 4 mults, then adds
m1=(d[0]-d[2])*gf[0]
m2=(d[1]+d[2])*((gf[0]+gf[1]+gf[2])/2)
m3=(d[2]-d[1])*((gf[0]-gf[1]+gf[2])/2)
m4=(d[1]-d[3])*gf[2]
wino=np.array([m1+m2+m3, m2-m3-m4])
print("2) Winograd F(2,3): max|naive - winograd| = %.2e | mults: naive=6 winograd=4 (-33%%)"%np.abs(naive-wino).max())
print("   (2D F(2x2,3x3): naive 36 mults -> Winograd 16, 2.25x fewer MULs, traded for cheap ADDs)")
