"""End-of-turn detection: has the speaker finished, or only paused?

A fixed silence timeout must be long (700+ ms) or it cuts people off mid-thought; that wait
is the single largest delay in the reply. Smart Turn v3.2 (pipecat-ai, BSD-2, 8 MB int8 ONNX,
Whisper-tiny encoder + linear head) looks at the last 8 s of the turn's audio and says whether
the turn is complete, so we can answer after ~250 ms of silence when it is, and keep waiting
when it isn't.
"""

from __future__ import annotations

import glob
import os
from typing import Optional

import numpy as np

from roplay.models import expand, spec

_SMART = spec("turn", "smart")  # configs/models.yaml
REPO = _SMART["hf"]  # pipecat-ai/smart-turn-v3
FILE = _SMART["file"]  # smart-turn-v3.2-cpu.onnx
SECONDS = 8
RATE = 16000


def export_torch(dst: str) -> None:
    """One-off: convert the fp32 ONNX to a torch module for the GPU (our ORT has no CUDA EP).
    onnx2torch lacks Reshape(allowzero=1); no target shape here contains 0, so 0 is equivalent."""
    import onnx
    import torch
    from huggingface_hub import hf_hub_download
    from onnx2torch import convert

    mo = onnx.load(hf_hub_download(REPO, FILE.replace("-cpu", "-gpu")))
    for node in mo.graph.node:
        if node.op_type == "Reshape":
            for a in node.attribute:
                if a.name == "allowzero":
                    a.i = 0
    torch.save(convert(mo).eval(), dst)


class SmartTurn:
    """Call with the turn's audio so far; returns P(turn complete).

    Input must be LEFT-padded to 8 s: right-padding (the feature extractor's default) makes
    every clip look finished -- on recorded G2 turns it scored sentences cut at 60% as 0.97;
    left-padded, cut sentences dropped to 0.05-0.96 while complete ones stayed 0.91-0.99.
    Runs the torch/CUDA copy (``torch_path``) when present, else the int8 ONNX on CPU
    (~250-430 ms on the Thor's 3 user cores -- too slow to sit in the audio path).
    """

    def __init__(self, path: Optional[str] = None, threads: int = 1, torch_path: Optional[str] = None,
                 device: str = "cuda"):
        from transformers import WhisperFeatureExtractor

        self.fe = WhisperFeatureExtractor(chunk_length=SECONDS)
        torch_path = torch_path or expand(_SMART["torch_path"])  # $ROPLAY_DATA/smart_turn_v3_2.pt
        self.torch = None
        if os.path.exists(torch_path):
            import torch

            self.torch, self.device = torch, device
            self.model = torch.load(torch_path, weights_only=False, map_location=device).eval()
            self(np.zeros(RATE, np.float32))  # warm up CUDA kernels
            return
        import onnxruntime as ort

        if path is None:
            hits = glob.glob(os.path.join(os.environ.get("HF_HOME", ""), "hub", "models--" + REPO.replace("/", "--"),
                                          "snapshots", "*", FILE))
            if hits:
                path = hits[0]
            else:
                from huggingface_hub import hf_hub_download

                path = hf_hub_download(REPO, FILE)
        so = ort.SessionOptions()
        # explicit thread counts: the Thor pins our session to 3 cores and ORT's default
        # affinity setup fails ("pthread_setaffinity_np ... Invalid argument")
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

    def __call__(self, audio: np.ndarray) -> float:
        """Probability that the turn ending with ``audio`` (16 kHz mono float) is complete."""
        x = audio[-SECONDS * RATE:]
        x = np.pad(x, (SECONDS * RATE - len(x), 0))  # left-pad: the turn ends at the window's end
        feats = self.fe(x, sampling_rate=RATE, return_tensors="np", padding="max_length",
                        max_length=SECONDS * RATE, truncation=True, do_normalize=True).input_features
        feats = feats.astype(np.float32)
        if self.torch is not None:
            with self.torch.inference_mode():
                out = self.model(self.torch.from_numpy(feats).to(self.device)).float().cpu().numpy()
        else:
            out = self.sess.run(None, {"input_features": feats})[0]
        v = float(np.asarray(out).reshape(-1)[0])
        return v if 0.0 <= v <= 1.0 else float(1 / (1 + np.exp(-v)))  # logits or probability
