import numpy as np, time
M=N=K=256
A=np.random.randint(-128,127,(M,K)).astype(np.int32)
B=np.random.randint(-128,127,(K,N)).astype(np.int32)
Af=A.astype(np.float32); Bf=B.astype(np.float32)
# optimized BLAS matmul (what MLAS/oneDNN roughly reach; this is single-threaded-ish numpy)
for _ in range(3): C=Af@Bf
reps=200
t=time.perf_counter()
for _ in range(reps): C=Af@Bf
ms=(time.perf_counter()-t)/reps*1000
gops=2*M*N*K/1e9/(ms/1000)
print(f"BLAS (numpy) fp32 matmul 256^3: {ms:.3f} ms/call, {gops:.1f} GOP/s")
print(f"-> naive scalar int8 loop was 2.61 GOP/s; BLAS here = {gops:.0f} GOP/s ({gops/2.61:.0f}x faster)")
