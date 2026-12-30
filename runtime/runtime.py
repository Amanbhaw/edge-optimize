"""edge_optimize.runtime — unified C-backed batched preprocessing + ONNX Runtime for ANY model.

All heavy preprocessing (resize + normalize + NCHW pack) runs in C (libedge_prep.so);
Python auto-detects the model input and its training-resize reference, batches N crops
into one onnxruntime run, and selects the EP. Modes (measured on RTX PRO 6000):
  cv2       -> prep_one_cv2_stretch   (OSNet/ReID; cv2 SIMD-exact, 8/8, 0 LSB on stretch)
  letterbox -> prep_one_letterbox_cv2 (YOLO; bit-exact vs ultralytics.LetterBox, 0 LSB)
  pil       -> prep_one_pil_exact     (timm/torchvision; bit-exact vs PIL.BILINEAR, 0 LSB)
  exact     -> norm_pack_rgb_u8_to_nchw (caller resizes with ref lib; C normalize+pack)
"""
import os, ctypes, numpy as np, onnxruntime as ort

class _LetterboxMeta(ctypes.Structure):
    _fields_ = [("scale", ctypes.c_float), ("pad_x", ctypes.c_float), ("pad_y", ctypes.c_float)]

_P8 = ctypes.POINTER(ctypes.c_uint8); _PF = ctypes.POINTER(ctypes.c_float); _PI = ctypes.POINTER(ctypes.c_int32)

PRESETS = {  # (mean, std, scale_is_1/255, swap_rb)
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "unit":     ((0.0, 0.0, 0.0),       (1.0, 1.0, 1.0)),      # yolo 0..1
}

class EdgeModel:
    def __init__(self, onnx_path, reference="auto", preset=None, mean=None, std=None,
                 crop_pct=1.0, dst_hw=None, use_trt=False, trt_fp16=True, cache_dir="./trt_cache"):
        probe = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inp = probe.get_inputs()[0]
        self.in_name, self.out_name = inp.name, probe.get_outputs()[0].name
        self.in_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
        del probe

        low = os.path.basename(onnx_path).lower()
        if reference == "auto":
            if "yolo" in low:                         reference = "letterbox"
            elif "osnet" in low or "reid" in low:     reference = "cv2"
            else:                                      reference = "pil"
        self.reference = reference

        sh = inp.shape
        if dst_hw is not None:                       # explicit override (needed for dynamic-spatial ONNX)
            self.dst_h, self.dst_w = int(dst_hw[0]), int(dst_hw[1])
        else:
            dh = int(sh[2]) if isinstance(sh[2], int) and sh[2] > 0 else None
            dw = int(sh[3]) if isinstance(sh[3], int) and sh[3] > 0 else None
            if dh is None or dw is None:             # dynamic H/W: fall back by model type
                dh, dw = (640, 640) if reference == "letterbox" else (224, 224)
            self.dst_h, self.dst_w = dh, dw

        if preset is None:
            preset = "unit" if reference == "letterbox" else "imagenet"
        pm, ps = PRESETS[preset]
        mean = np.float32(mean if mean is not None else pm)
        std  = np.float32(std  if std  is not None else ps)
        self.crop_pct = float(crop_pct)
        self._alpha = (ctypes.c_float*3)(*((1.0/255.0)/std))
        self._beta  = (ctypes.c_float*3)(*(-mean/std))
        self._mean, self._std = mean, std

        providers = []
        if use_trt:
            providers.append(("TensorrtExecutionProvider", {
                "trt_fp16_enable": bool(trt_fp16), "trt_engine_cache_enable": True,
                "trt_engine_cache_path": cache_dir,
                "trt_profile_min_shapes": f"{self.in_name}:1x3x{self.dst_h}x{self.dst_w}",
                "trt_profile_opt_shapes": f"{self.in_name}:8x3x{self.dst_h}x{self.dst_w}",
                "trt_profile_max_shapes": f"{self.in_name}:64x3x{self.dst_h}x{self.dst_w}"}))
        providers += ["CUDAExecutionProvider", "CPUExecutionProvider"]
        so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)
        self.active_ep = self.sess.get_providers()[0]

        lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libedge_prep.so")
        self.lib = ctypes.CDLL(lib_path)
        self.lib.prep_one_cv2_stretch.argtypes = [_P8,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,_PF,ctypes.c_int,ctypes.c_int,_PF,_PF]
        self.lib.prep_one_letterbox_cv2.argtypes = [_P8,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,_PF,ctypes.c_int,ctypes.c_int,ctypes.c_uint8,_PF,_PF,ctypes.POINTER(_LetterboxMeta)]
        self.lib.prep_one_pil_exact.argtypes = [_P8,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_float,_PF,ctypes.c_int,ctypes.c_int,_P8,_PI,_PF,_PF]
        self._scratch = np.empty(4096*2048*3, np.uint8)
        self._wsc = np.empty((2048+2048)*64, np.int32)

    def preprocess(self, frame_bgr, boxes=None):
        h, w = frame_bgr.shape[:2]
        if boxes is None: boxes = [[0,0,w,h]]
        n = len(boxes)
        buf = np.empty((n,3,self.dst_h,self.dst_w), np.float32)
        fc = np.ascontiguousarray(frame_bgr, np.uint8); fptr = fc.ctypes.data_as(_P8)
        metas = []
        for i,b in enumerate(boxes):
            x1,y1,x2,y2 = int(b[0]),int(b[1]),int(b[2]),int(b[3])
            dptr = buf[i].ctypes.data_as(_PF)
            if self.reference == "letterbox":
                m = _LetterboxMeta()
                self.lib.prep_one_letterbox_cv2(fptr,h,w,x1,y1,x2,y2,dptr,self.dst_h,self.dst_w,114,self._alpha,self._beta,ctypes.byref(m))
                metas.append((m.scale,m.pad_x,m.pad_y))
            elif self.reference == "pil":
                self.lib.prep_one_pil_exact(fptr,h,w,x1,y1,x2,y2,1,self.crop_pct,dptr,self.dst_h,self.dst_w,
                    self._scratch.ctypes.data_as(_P8),self._wsc.ctypes.data_as(_PI),self._alpha,self._beta)
            else:  # cv2 stretch (ReID/default)
                self.lib.prep_one_cv2_stretch(fptr,h,w,x1,y1,x2,y2,dptr,self.dst_h,self.dst_w,self._alpha,self._beta)
        return buf.astype(self.in_dtype, copy=False), metas

    def run(self, frame_bgr, boxes=None):
        x, metas = self.preprocess(frame_bgr, boxes)
        out = self.sess.run([self.out_name], {self.in_name: x})[0]
        return out, metas

    run_crops = run  # alias for the Orin GPU-fused benchmark script

    def _reference_tensor(self, frame_bgr, boxes):
        """numpy/cv2 or PIL reference preprocess for the fidelity gate."""
        import cv2
        h,w = frame_bgr.shape[:2]; n=len(boxes); buf=np.empty((n,3,self.dst_h,self.dst_w),np.float32)
        for i,b in enumerate(boxes):
            x1,y1,x2,y2 = max(0,int(b[0])),max(0,int(b[1])),min(w,int(b[2])),min(h,int(b[3]))
            crop = frame_bgr[y1:y2,x1:x2]
            if self.reference == "pil":
                from PIL import Image
                rgb = np.asarray(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)).resize((self.dst_w,self.dst_h),Image.Resampling.BILINEAR))
            else:
                r = cv2.resize(crop,(self.dst_w,self.dst_h),interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(r,cv2.COLOR_BGR2RGB)
            buf[i] = np.transpose((rgb.astype(np.float32)/255.0 - self._mean)/self._std,(2,0,1))
        return buf.astype(self.in_dtype, copy=False)

    def fidelity_gate(self, frame_bgr, boxes, top1=True, cos_thresh=0.9995):
        """Compare C-fast preprocess vs reference; returns (passed, cosine, top1_agree)."""
        xc,_ = self.preprocess(frame_bgr, boxes)
        xr = self._reference_tensor(frame_bgr, boxes)
        oc = self.sess.run([self.out_name], {self.in_name: xc})[0]
        orf = self.sess.run([self.out_name], {self.in_name: xr})[0]
        cos = float(np.mean(np.sum(oc*orf,1)/(np.linalg.norm(oc,axis=1)*np.linalg.norm(orf,axis=1)+1e-12)))
        agree = int((oc.argmax(1)==orf.argmax(1)).sum()) if (top1 and oc.ndim==2 and oc.shape[1]>1) else len(boxes)
        passed = cos >= cos_thresh and agree == len(boxes)
        return passed, cos, agree
