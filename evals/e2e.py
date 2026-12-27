import numpy as np, glob, sys
from PIL import Image
sys.argv=['x']  # keep argparse away
import edge_optimize as e

M="/home/aman/yolo11n.onnx"
imgs=sorted(glob.glob('/home/aman/_datasets/coco128/images/train2017/*.jpg'))[:16]
real=[np.asarray(Image.open(p).convert('RGB').resize((640,640)),np.float32).transpose(2,0,1)[None]/255 for p in imgs]
noise=[np.random.rand(1,3,640,640).astype(np.float32) for _ in range(16)]

print("\n===== REAL coco128 calib (should be natural -> gate decides on fidelity) =====")
e.optimize(M, input_shape=(1,3,640,640), calib=real, mode="int8", report=False, gate=0.90)
print("\n===== UNIFORM-NOISE calib (should be UNVERIFIED by the guard, even though frames passed) =====")
e.optimize(M, input_shape=(1,3,640,640), calib=noise, mode="int8", report=False, gate=0.90)
