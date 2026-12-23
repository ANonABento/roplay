"""The GPU half of the 12-22 person detector eval (docs/research/nav_sim2_sim2-person.md), run on the Spark (GB10) in a
venv with torch + rfdetr + tensorrt-cu13<11 (TensorRT 11 dropped the FP16 builder flag; the Thor's JetPack has 10.x).
Standalone: imports nothing from the repo but roplay/perception/person_det.py, loaded by path (copy it beside).

    python person_det_spark.py teach <evalset>            # det_{large,nano,small,medium,frcnn}.json (torch, 0.2 floor)
    python person_det_spark.py reid <evalset>             # OSNet x0.25 / x1.0 embeddings of RF-DETR-L boxes >= 0.5
    python person_det_spark.py trt <evalset> nano_sq small_sq ...   # export ONNX, fp16 engine, eval + time detect()

<evalset>: the folder scripts/person_det_eval.py `pack` writes (manifest.json + <key>.jpg [+ <key>_depth.npy]).
"""

from __future__ import annotations

import glob
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SIZES = {"nano_sq": ("RFDETRNano", None), "nano_256x384": ("RFDETRNano", (256, 384)),
         "small_sq": ("RFDETRSmall", None), "small_320x512": ("RFDETRSmall", (320, 512)),
         "medium_sq": ("RFDETRMedium", None)}
OSNET = {"x0_25": "osnet_x0_25_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_"
                  "jitter.pth",
         "x1_0": "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_"
                 "jitter.pth"}



def _load(p):
    return json.loads(Path(p).read_text())


def _save(obj, p) -> None:
    Path(p).write_text(json.dumps(obj))

def _images(d):
    from PIL import Image

    for m in _load(f"{d}/manifest.json"):
        yield m, Image.open(f"{d}/{m['key']}.jpg").convert("RGB")


def teach(d: str) -> None:
    import rfdetr
    import torch
    import torchvision

    torch.set_num_threads(2)
    for which in ("large", "nano", "small", "medium", "frcnn"):
        out = {}
        if which == "frcnn":
            w = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
            net = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=w).cuda().eval()
            for m, im in _images(d):
                x = torch.from_numpy(np.asarray(im).copy()).cuda().permute(2, 0, 1).float() / 255
                with torch.no_grad():
                    r = net([x])[0]
                k = (r["labels"] == 1) & (r["scores"] >= 0.2)
                out[m["key"]] = np.c_[r["boxes"][k].cpu().numpy(), r["scores"][k].cpu().numpy()].round(3).tolist()
        else:
            model = getattr(rfdetr, "RFDETR" + which.capitalize())()
            for m, im in _images(d):
                det = model.predict(im, threshold=0.2)
                k = det.class_id == 1  # COCO category id (class_names is 0-based: not that)
                out[m["key"]] = np.c_[det.xyxy[k], det.confidence[k]].round(3).tolist()
        _save(out, f"det_{which}.json")
        print("done", which, flush=True)


def reid(d: str) -> None:
    import torch
    from huggingface_hub import hf_hub_download

    import torchreid.reid.models.osnet as osn  # (torchreid 0.2.5's osnet.py, MIT; on the path)

    det = _load("det_large.json")
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    for name, fn in OSNET.items():
        net = getattr(osn, "osnet_" + name)(num_classes=1000, pretrained=False)
        sd = torch.load(hf_hub_download("kaiyangzhou/osnet", fn), map_location="cpu")
        sd = {k.replace("module.", ""): v for k, v in sd.get("state_dict", sd).items() if not k.startswith("classifier")}
        net.load_state_dict(sd, strict=False)
        net = net.cuda().eval()
        keys, feats = [], []
        for m, im in _images(d):
            bx = [b for b in det[m["key"]] if b[4] >= 0.5]
            if not bx:
                continue
            crops = [np.asarray(im.crop(tuple(int(v) for v in b[:4])).resize((128, 256))) for b in bx]
            x = torch.from_numpy(np.stack(crops)).cuda().permute(0, 3, 1, 2).float() / 255
            with torch.no_grad():
                f = torch.nn.functional.normalize(net((x - mean) / std), dim=1).cpu().numpy()
            keys += [f"{m['key']}|{j}" for j in range(len(bx))]
            feats += list(f)
        torch.onnx.export(net, torch.randn(1, 3, 256, 128).cuda(), f"osnet_{name}.onnx", input_names=["images"],
                          output_names=["feat"], dynamic_axes={"images": {0: "n"}}, opset_version=17, dynamo=False)
        np.savez(f"reid_{name}.npz", keys=np.array(keys), feats=np.array(feats, np.float32))


def trt_eval(d: str, tags) -> None:
    import rfdetr
    import tensorrt as trt

    spec = importlib.util.spec_from_file_location("person_det", "person_det.py")
    pd = importlib.util.module_from_spec(spec)
    sys.modules["person_det"] = pd
    spec.loader.exec_module(pd)
    log = trt.Logger(trt.Logger.WARNING)
    for tag in tags:
        cls, shape = SIZES[tag]
        out_dir = f"onnx/{tag}"
        os.makedirs(out_dir, exist_ok=True)
        m = getattr(rfdetr, cls)()
        m.export(output_dir=out_dir, shape=shape, verbose=False) if shape else m.export(output_dir=out_dir, verbose=False)
        onnx = glob.glob(out_dir + "/*.onnx")[0]
        b = trt.Builder(log)
        net = b.create_network(0)
        trt.OnnxParser(net, log).parse(Path(onnx).read_bytes())
        c = b.create_builder_config()
        c.set_flag(trt.BuilderFlag.FP16)
        eng = onnx[:-5] + ".engine"
        Path(eng).write_bytes(b.build_serialized_network(net, c))
        det = pd.TrtPersonDetector(eng, min_score=0.2)
        out, ms = {}, []
        for mm, im in _images(d):
            bx = det.detect(np.asarray(im))
            ms.append(det.ms)
            out[mm["key"]] = [[round(x.x0, 1), round(x.y0, 1), round(x.x1, 1), round(x.y1, 1), round(x.score, 3)]
                              for x in bx]
        _save(out, f"det_{tag}.json")
        frames = [np.asarray(im.resize((640, 400))) for _, im in list(_images(d))[:50]]
        t = []
        for _ in range(3):
            for x in frames:
                t0 = time.perf_counter()
                det.detect(x)
                t.append((time.perf_counter() - t0) * 1000)
        print(tag, "detect() ms on 640x400, GPU pre/post: p50", round(float(np.median(t[10:])), 2), "p95",
              round(float(np.quantile(t[10:], 0.95)), 2), flush=True)


if __name__ == "__main__":
    cmd, d = sys.argv[1], sys.argv[2]
    {"teach": lambda: teach(d), "reid": lambda: reid(d), "trt": lambda: trt_eval(d, sys.argv[3:])}[cmd]()
