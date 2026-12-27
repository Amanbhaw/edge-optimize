import numpy as np

# Reproduce their StreamingCalibrator logic EXACTLY (including the moving max_val)
class StreamingCalibrator:
    BINS=2048
    def __init__(self):
        self.hist=np.zeros(self.BINS,dtype=np.uint64)
        self.max_val=1e-6
        self.total=0
    def observe(self,data):
        for v in data:
            a=abs(float(v))
            if a>self.max_val: self.max_val=a           # <-- max_val changes DURING binning
            b=int((a/self.max_val)*(self.BINS-1))
            if b>=self.BINS: b=self.BINS-1
            self.hist[b]+=1
            self.total+=1
    def scale(self,p=0.999):
        target=self.total*p
        c=0
        for i in range(self.BINS):
            c+=self.hist[i]
            if c>=target:
                thr=((i+1)/self.BINS)*self.max_val
                return thr/127.0
        return self.max_val/127.0

# realistic heavy-tailed activation: mostly small, rare big outliers
rng=np.random.default_rng(0)
acts=np.abs(rng.standard_normal(200000))*0.5
acts[::5000]*=40   # outliers

# TRUE 99.9 percentile (store-all, ground truth)
true_p999=np.percentile(acts,99.9)
true_scale=true_p999/127.0

# streaming in ORIGINAL order
c=StreamingCalibrator(); c.observe(acts); s_order=c.scale()
# streaming if the big outliers came FIRST (max_val stabilizes early)
acts_sorted=np.sort(acts)[::-1]
c2=StreamingCalibrator(); c2.observe(acts_sorted); s_first=c2.scale()

print(f"TRUE   99.9 scale            : {true_scale:.5f}")
print(f"STREAM scale (natural order) : {s_order:.5f}   err {abs(s_order-true_scale)/true_scale*100:5.1f}%")
print(f"STREAM scale (outliers first): {s_first:.5f}   err {abs(s_first-true_scale)/true_scale*100:5.1f}%")
print("-> same data, different ORDER gives different scale = order-dependent = buggy" if abs(s_order-s_first)/true_scale>0.02 else "-> order-stable")

# entropy check on real heavy-tailed vs uniform random
def entropy_of(data):
    c=StreamingCalibrator(); c.observe(data)
    h=c.hist.astype(float); tot=h.sum()
    p=h[h>0]/tot
    return float(-(p*np.log2(p)).sum())
uni=rng.uniform(-5,5,200000)
print(f"entropy real heavy-tail: {entropy_of(acts):.2f}   entropy uniform-random: {entropy_of(uni):.2f}   (their guard: <9.5 = 'real')")
