"""Face detection (SCRFD det_10g) and recognition (ArcFace w600k_r50) from InsightFace's buffalo_l pack.

The models run on the fastest chip that gives the same answers as the plain processor: an NPU, the graphics card
(Intel through OpenVINO, NVIDIA/AMD/Intel through DirectML), or the CPU. Each candidate is checked against the CPU
on a test input first; a chip whose answers differ (a bad driver) is skipped, so the worst case is slower, never wrong.
"""
import os, time
import numpy as np
import cv2
from config import MODELS, DATA

ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
REC_BATCH = 8


def _runner(kind, dev, name, shape):
    """a function blob -> list of outputs (model order) for one model on one chip"""
    path = os.path.join(MODELS, name)
    if not os.path.isfile(path):
        raise RuntimeError(f"the face model {name} is missing: run install.ps1 first")
    if kind == "openvino":
        import openvino as ov
        core = ov.Core()
        core.set_property({"CACHE_DIR": os.path.join(DATA, "cache")})   # NPU/GPU compiles take seconds; cache them
        m = core.read_model(path)
        m.reshape({m.inputs[0].any_name: shape})
        cm = core.compile_model(m, dev, {"PERFORMANCE_HINT": "LATENCY"})
        return lambda x: [cm(x)[o] for o in cm.outputs]
    import onnxruntime as ort
    so = ort.SessionOptions()
    prov = [("DmlExecutionProvider", {"device_id": dev})] if kind == "dml" else ["CPUExecutionProvider"]
    if kind == "dml":
        so.enable_mem_pattern = False
    s = ort.InferenceSession(path, so, providers=prov)
    inp = s.get_inputs()[0].name
    return lambda x: s.run(None, {inp: x})


def _candidates(use_gpu):
    c, devs = [], []
    try:
        import openvino as ov
        devs = ov.Core().available_devices
    except Exception:
        pass
    if "NPU" in devs:
        c.append(("openvino", "NPU"))
    if use_gpu:
        c += [("openvino", d) for d in devs if d.startswith("GPU")]
        try:
            import onnxruntime as ort
            if "DmlExecutionProvider" in ort.get_available_providers():
                c.append(("dml", 0))   # shortcut: only the main graphics adapter; add device_id 1 for a second card if asked
        except Exception:
            pass
    c.append(("openvino", "CPU") if devs else ("ort", "CPU"))
    return c


def _same(a, b, rec):
    if any(not np.isfinite(x).all() for x in a):
        return False
    if rec:   # embeddings: same direction
        x, y = a[0].ravel(), b[0].ravel()
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9)) > 0.98
    return all(np.abs(x - y).max() < 0.05 for x, y in zip(a, b))   # detection scores/boxes, fp16 chips differ a little


def pick(name, shape, use_gpu, rec):
    """fastest chip whose answers match the CPU's -> (runner, label)"""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.6, shape).astype(np.float32)
    x += np.linspace(-1, 1, shape[-1], dtype=np.float32)   # some structure, so outputs aren't all zero
    cands = _candidates(use_gpu)
    ref_kind = cands[-1]
    ref = _runner(*ref_kind, name, shape)
    want = ref(x)
    best, best_t = (ref, f"{ref_kind[1]}"), None
    for kind, dev in cands[:-1]:
        try:
            run = _runner(kind, dev, name, shape)
            got = run(x)
            if not _same(got, want, rec):
                print(f"  {name}: {kind} {dev} gives different answers, not used", flush=True)
                continue
            t0 = time.perf_counter()
            for _ in range(3):
                run(x)
            t = (time.perf_counter() - t0) / 3
            if best_t is None or t < best_t:
                best, best_t = (run, f"{dev if kind == 'openvino' else 'DirectML'}"), t
        except Exception as e:
            print(f"  {name}: {kind} {dev} not usable ({str(e)[:80]})", flush=True)
    if best_t is not None:   # a chip passed; is it actually faster than the CPU?
        t0 = time.perf_counter()
        for _ in range(3):
            ref(x)
        if (time.perf_counter() - t0) / 3 <= best_t:
            best = (ref, ref_kind[1])
    return best


def _nms(dets, thresh):
    x1, y1, x2, y2, s = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = s.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1); h = np.maximum(0.0, yy2 - yy1 + 1)
        ovr = (w * h) / (areas[i] + areas[order[1:]] - w * h)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class FaceEngine:
    def __init__(self, det_size=(960, 960), det_thresh=0.5, use_gpu=True):
        self.dw, self.dh = det_size   # a big canvas so small faces in group photos survive
        self.det, d1 = pick("det_10g.onnx", [1, 3, self.dh, self.dw], use_gpu, rec=False)
        self.rec, d2 = pick("w600k_r50.onnx", [REC_BATCH, 3, 112, 112], use_gpu, rec=True)
        self.device = f"finding faces on {d1}, recognising them on {d2}"
        self.det_thresh = det_thresh
        self.strides = [8, 16, 32]
        self._centers = {}

    def _anchor_centers(self, h, w, stride):
        key = (h, w, stride)
        if key not in self._centers:
            c = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
            c = (c * stride).reshape(-1, 2)
            self._centers[key] = np.stack([c] * 2, axis=1).reshape(-1, 2)   # 2 anchors per place
        return self._centers[key]

    def detect(self, img):
        """img: BGR uint8. Returns list of (box[x1,y1,x2,y2], score, kps[5,2])."""
        ih, iw = img.shape[:2]
        scale = min(self.dh / ih, self.dw / iw)
        nh, nw = int(round(ih * scale)), int(round(iw * scale))
        canvas = np.zeros((self.dh, self.dw, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (self.dw, self.dh), (127.5, 127.5, 127.5), swapRB=True)
        outs = [o[0] if o.ndim == 3 else o for o in self.det(blob)]
        fmc = len(self.strides)
        boxes_all, scores_all, kps_all = [], [], []
        for i, st in enumerate(self.strides):
            scores = outs[i].reshape(-1)
            bbox = outs[i + fmc].reshape(-1, 4) * st
            kps = outs[i + 2 * fmc].reshape(-1, 10) * st
            centers = self._anchor_centers(self.dh // st, self.dw // st, st)
            pos = np.where(scores >= self.det_thresh)[0]
            if pos.size == 0:
                continue
            c, b = centers[pos], bbox[pos]
            boxes = np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], axis=-1)
            k = kps[pos].reshape(-1, 5, 2) + c[:, None, :]
            boxes_all.append(boxes); scores_all.append(scores[pos]); kps_all.append(k)
        if not boxes_all:
            return []
        boxes = np.vstack(boxes_all) / scale
        scores = np.concatenate(scores_all)
        kps = np.vstack(kps_all) / scale
        keep = _nms(np.hstack([boxes, scores[:, None]]).astype(np.float32), 0.4)
        return [(boxes[i], float(scores[i]), kps[i]) for i in keep]

    @staticmethod
    def align(img, kps, size=112):
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST * (size / 112.0), method=cv2.LMEDS)
        return cv2.warpAffine(img, M, (size, size), borderValue=0)

    def embed(self, chips):
        """chips: aligned 112x112 BGR faces. Returns L2-normalised (n,512)."""
        if not chips:
            return np.zeros((0, 512), np.float32)
        out = []
        for i in range(0, len(chips), REC_BATCH):
            part = chips[i:i + REC_BATCH]
            pad = part + [part[0]] * (REC_BATCH - len(part))
            blob = cv2.dnn.blobFromImages(pad, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            out.append(self.rec(blob)[0][:len(part)])
        e = np.vstack(out)
        return e / np.linalg.norm(e, axis=1, keepdims=True)


def face_quality(box, score, kps, chip):
    """Heuristic 0..1 score: bigger, sharper, more frontal, confident faces win. -> (quality, frontal, sharpness)"""
    h = box[3] - box[1]
    size_f = min(1.0, h / 110.0)
    le, re, nose = kps[0], kps[1], kps[2]
    eye_d = np.linalg.norm(re - le) + 1e-6
    yaw = abs(nose[0] - (le + re)[0] / 2) / eye_d          # 0 = frontal
    frontal = max(0.0, 1.0 - yaw * 1.6)
    sharp = cv2.Laplacian(cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    sharp_f = sharp / (sharp + 120.0)
    return float(score * (0.35 + 0.65 * size_f) * (0.3 + 0.7 * frontal) * (0.3 + 0.7 * sharp_f)), float(frontal), float(sharp)
