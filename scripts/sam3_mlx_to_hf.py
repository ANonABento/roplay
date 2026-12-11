"""Write a transformers-format SAM 3 checkpoint from the MLX one (`mlx-community/sam3-bf16`).

The official `facebook/sam3` is gated on the Hub; until access comes through, this turns the
already-downloaded MLX bf16 conversion of it back into the layout `facebook/sam3` has, so
`TorchSam3` (roplay/perception/eyes/segment.py) can load it on any torch device (the Thor's CUDA).

    python scripts/sam3_mlx_to_hf.py ~/models/sam3-hf          # any env with torch + safetensors
    ROPLAY_SAM3=~/models/sam3-hf  ...                           # TorchSam3 then loads from there

The MLX checkpoint has the same 1797 tensor names as transformers' Sam3VideoModel (detector_model.*,
tracker_model.*, tracker_neck.*); only the 4-D conv weights differ, in MLX's channels-last layout:
Conv2d (out, kh, kw, in) -> torch (out, in, kh, kw); ConvTranspose2d (out, kh, kw, in) -> torch
(in, out, kh, kw) -- the inverse of mlx_vlm's `Model.sanitize`. Weights stay bf16 (as published).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

CONV_T = ("scale_layers.", "upscale_conv")  # ConvTranspose2d weights (mlx_vlm sanitize's list)
NOT_CONV = ("memory_temporal_positional_encoding",)  # 4-D, but not a conv weight
COPY = ("config.json", "processor_config.json", "special_tokens_map.json", "tokenizer_config.json",
        "tokenizer.json", "vocab.json", "merges.txt")


def to_torch_layout(key: str, t):
    """One MLX tensor -> the torch layout (a torch tensor in, a torch tensor out)."""
    if t.ndim != 4 or any(p in key for p in NOT_CONV):
        return t
    if any(p in key for p in CONV_T):
        return t.permute(3, 0, 1, 2).contiguous()
    return t.permute(0, 3, 1, 2).contiguous()


def convert(src: Path, out: Path) -> int:
    from safetensors import safe_open
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    sd = {}
    for f in sorted(src.glob("*.safetensors")):
        with safe_open(str(f), "pt") as s:
            for k in s.keys():
                sd[k] = to_torch_layout(k, s.get_tensor(k))
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    for name in COPY:
        if (src / name).exists():
            shutil.copy(src / name, out / name)
    (out / "SOURCE.json").write_text(json.dumps({"from": str(src), "by": "scripts/sam3_mlx_to_hf.py",
                                                 "tensors": len(sd)}, indent=1))
    return len(sd)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="output folder (transformers format)")
    ap.add_argument("--src", default="mlx-community/sam3-bf16", help="MLX repo id (HF cache) or a local folder")
    a = ap.parse_args(argv)
    src = Path(a.src).expanduser()
    if not src.is_dir():
        from huggingface_hub import snapshot_download

        src = Path(snapshot_download(a.src))
    n = convert(src, Path(a.out).expanduser())
    print(f"{n} tensors -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
