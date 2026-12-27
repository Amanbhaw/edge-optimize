import numpy as np, torch, torch.nn as nn, os, sys
sys.argv=['x']; import edge_optimize as e
torch.manual_seed(0); np.random.seed(0)
d,k=256,256
def hadamard(n):
    H=torch.tensor([[1.0]])
    while H.shape[0]<n: H=torch.cat([torch.cat([H,H],1),torch.cat([H,-H],1)],0)
    return H/np.sqrt(n)
Q=hadamard(k)

# 2 adjacent linears, NO non-linearity (V_proj->Out_proj style). Inject MASSIVE outliers into intermediate.
L1=nn.Linear(d,k,bias=False); L2=nn.Linear(k,d,bias=False)
with torch.no_grad():
    L1.weight*=0.1; L2.weight*=0.1
    oc=torch.randperm(k)[:4]; L1.weight[oc]*=15.0          # 4 intermediate channels blow up (massive activation)
class M(nn.Module):
    def __init__(s,a,b): super().__init__(); s.a=a; s.b=b
    def forward(s,x): return s.b(s.a(x))
m=M(L1,L2).eval()
# QuaRot-folded twin: L1'=Q@L1, L2'=L2@Q^T  (FP output identical)
L1r=nn.Linear(d,k,bias=False); L2r=nn.Linear(k,d,bias=False)
with torch.no_grad():
    L1r.weight.copy_(Q@L1.weight); L2r.weight.copy_(L2.weight@Q.T)
mr=M(L1r,L2r).eval()

x=torch.randn(8,d)*0.3
with torch.no_grad():
    y=m(x); yr=mr(x)
print("FP preserve cosine(y, y_quarot):", float(torch.sum(y*yr)/(y.norm()*yr.norm())))

def export(mod,p):
    torch.onnx.export(mod,x,p,input_names=['x'],output_names=['y'],
        dynamic_axes={'x':{0:'b'},'y':{0:'b'}},opset_version=13)
export(m,'/tmp/claude-1000/s/708803589893/scratchpad/m.onnx')
export(mr,'/tmp/claude-1000/s/708803589893/scratchpad/mr.onnx')

# real calib = real-ish inputs
calib=[(torch.randn(1,d)*0.3).numpy().astype(np.float32) for _ in range(32)]
import onnxruntime as ort
def fp_out(p):
    s=ort.InferenceSession(p,providers=['CPUExecutionProvider']); return s.run(None,{'x':x.numpy()})[0]
def int8_cos(src):
    dst=src.replace('.onnx','_int8.onnx')
    e.quantize(src,dst,calib=calib,input_shape=(1,d),exclude_head=False)
    fo=fp_out(src); qo=fp_out(dst)
    return float(np.sum(fo*qo)/(np.linalg.norm(fo)*np.linalg.norm(qo)))
print("naive  static-INT8 cosine vs FP32:", round(int8_cos('/tmp/claude-1000/s/708803589893/scratchpad/m.onnx'),4))
print("QuaRot static-INT8 cosine vs FP32:", round(int8_cos('/tmp/claude-1000/s/708803589893/scratchpad/mr.onnx'),4))
