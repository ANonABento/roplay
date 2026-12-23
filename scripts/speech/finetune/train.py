"""Fine-tune Nemotron Speech Streaming EN 0.6B (the live STT) on our robot + synthetic speech, with real human
speech (Common Voice + LibriSpeech) in every batch against forgetting, and MUSAN / robot-fan noise + OpenSLR 28
reverb mixed in on the fly (lhotse).

Kept as live: the cache-aware streaming setup, att_context [70, 6] (560 ms lookahead) -- the only context trained
(the released model samples 4 lookaheads; ours runs one), same tokenizer, same decoder. Low learning rate.
Resumable: exp_manager picks up <exp>/checkpoints/*last.ckpt; run it again after a power cut.

  venv_asr/bin/python -I train.py --max-steps 5000            # (run.sh does this)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

ROOT = Path(os.environ.get("ROPLAY_SPEECH", Path.home() / "roplay-cb/speech"))
BASE = "nvidia/nemotron-speech-streaming-en-0.6b"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=str(ROOT / "finetune/exp"))
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--steps-per-epoch", type=int, default=500, help="validation + checkpoint every this many steps")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--batch-duration", type=float, default=360.0, help="seconds of audio per batch")
    ap.add_argument("--real-share", type=float, default=0.35, help="share of each batch's cuts from real speech")
    ap.add_argument("--robot-share", type=float, default=0.08, help="share from the robot-recorded utterances")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-noise", action="store_true", help="skip MUSAN/robot noise and RIR (smoke tests)")
    a = ap.parse_args()

    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    import numpy as np
    # NeMo's RNNT loss kernel needs numba-cuda (installed in venv_asr: numba's built-in CUDA target fails on the
    # GB10 / CUDA 13), and numba-cuda 0.30 still refers to np.row_stack, removed in numpy 2.5.
    np.row_stack = getattr(np, "row_stack", np.vstack)
    import lightning.pytorch as pl
    import torch
    # Loader workers are forked (spawn can't pickle NeMo's tokenizer). With a multi-threaded OpenMP pool in this
    # process they hung on an inherited lock at the first batch (smoke test 12-18): one CPU thread here.
    torch.set_num_threads(1)
    from omegaconf import OmegaConf, open_dict

    import nemo.collections.asr as nemo_asr
    from nemo.utils.exp_manager import exp_manager

    D = ROOT / "finetune/data"
    exp = Path(a.exp)
    exp.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    model = nemo_asr.models.ASRModel.from_pretrained(BASE, map_location="cpu")
    enc = model.encoder
    enc.att_context_size_all = [[70, 6]]  # train only the live lookahead (weights don't depend on the context)
    enc.set_default_att_context_size([70, 6])

    # Batch mix (lhotse samples sources by these weights, per cut): ours (synthetic + robot) and real speech.
    real = []
    if (D / "cv100.json").exists():
        real.append((D / "cv100.json", 2 / 3))
    if (D / "ls100.json").exists():
        real.append((D / "ls100.json", 1 / 3))
    tot = sum(w for _, w in real) or 1
    srcs = [(D / "ours_tts.json", 1 - a.real_share - a.robot_share), (D / "ours_robot.json", a.robot_share)]
    srcs += [(p, a.real_share * w / tot) for p, w in real]
    if not real:  # real speech not prepared yet: ours only (smoke test)
        srcs = [(D / "ours_tts.json", 1 - a.robot_share), (D / "ours_robot.json", a.robot_share)]
    input_cfg = [dict(type="nemo", manifest_filepath=str(p), weight=round(w, 4), tags=dict(src=p.stem))
                 for p, w in srcs]
    print("mix:", [(c["tags"]["src"], c["weight"]) for c in input_cfg], flush=True)

    seed = int(time.time()) % 100000  # a new data order after each resume
    train_ds = dict(use_lhotse=True, input_cfg=input_cfg, sample_rate=16000, shuffle=True, num_workers=a.workers,
                    pin_memory=True, text_field="text", batch_duration=a.batch_duration, quadratic_duration=30,
                    use_bucketing=True, num_buckets=8, bucket_buffer_size=20000, shuffle_buffer_size=10000,
                    max_duration=20.0, min_duration=0.3, seed=seed, shard_seed="randomized",
                    force_infinite=True)
    if not a.no_noise and (D / "noise_cuts.jsonl.gz").exists():
        train_ds.update(noise_path=str(D / "noise_cuts.jsonl.gz"), noise_snr=[0.0, 20.0], noise_mix_prob=0.4)
    if not a.no_noise and (D / "rirs.jsonl.gz").exists():
        train_ds.update(rir_enabled=True, rir_path=str(D / "rirs.jsonl.gz"), rir_prob=0.25)
    print("noise:", train_ds.get("noise_path"), "rir:", train_ds.get("rir_path"), flush=True)
    val_ds = dict(use_lhotse=True, manifest_filepath=str(ROOT / "manifests/val.json"), sample_rate=16000,
                  shuffle=False, num_workers=2, pin_memory=True, text_field="text", batch_size=32)

    with open_dict(model.cfg):
        model.cfg.train_ds = OmegaConf.create(train_ds)
        model.cfg.validation_ds = OmegaConf.create(val_ds)

    trainer = pl.Trainer(devices=1, accelerator="gpu", precision="bf16-mixed", max_steps=a.max_steps,
                         limit_train_batches=a.steps_per_epoch, val_check_interval=a.steps_per_epoch,
                         check_val_every_n_epoch=1, use_distributed_sampler=False, gradient_clip_val=1.0,
                         log_every_n_steps=25, enable_checkpointing=False, logger=False,
                         num_sanity_val_steps=0, enable_progress_bar=False, callbacks=[Progress(exp, a)])
    exp_manager(trainer, OmegaConf.create(dict(
        exp_dir=str(exp.parent), name=exp.name, use_datetime_version=False, version="run",
        resume_if_exists=True, resume_ignore_no_checkpoint=True, create_tensorboard_logger=True,
        create_checkpoint_callback=True,
        checkpoint_callback_params=dict(monitor="val_wer", mode="min", save_top_k=-1, save_last=True,
                                        always_save_nemo=False, save_nemo_on_train_end=True,
                                        filename="ft--{val_wer:.4f}-{step}"))))
    model.set_trainer(trainer)
    model.setup_training_data(model.cfg.train_ds)
    model.setup_multiple_validation_data(model.cfg.validation_ds)
    model.setup_optimization(OmegaConf.create(dict(
        name="adamw", lr=a.lr, betas=[0.9, 0.98], weight_decay=1e-3,
        sched=dict(name="CosineAnnealing", warmup_steps=a.warmup, min_lr=1e-6, max_steps=a.max_steps))))
    trainer.fit(model)
    if trainer.global_step >= a.max_steps:
        (exp / "TRAIN_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))


try:
    import lightning.pytorch as _pl
    _Callback = _pl.Callback
except Exception:  # pragma: no cover
    _Callback = object


class Progress(_Callback):
    """One JSON line per 25 steps in <exp>/progress.jsonl (step, loss, lr, s/step, memory); stops on NaN runs."""

    def __init__(self, exp: Path, a):
        self.f = exp / "progress.jsonl"
        self.a = a
        self.t = None
        self.bad = 0
        self.losses = []

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        import torch
        loss = outputs["loss"].item() if isinstance(outputs, dict) and "loss" in outputs else float("nan")
        if not math.isfinite(loss):
            self.bad += 1
            if self.bad >= 20:
                (Path(self.f).parent / "STOPPED_NAN").write_text(f"step {trainer.global_step}\n")
                trainer.should_stop = True
        else:
            self.bad = 0
            self.losses.append(loss)
        s = trainer.global_step
        if s % 25 == 0:
            now = time.time()
            dt = (now - self.t[1]) / max(s - self.t[0], 1) if self.t else None
            self.t = (s, now)
            row = dict(t=time.strftime("%m-%d %H:%M:%S"), step=s, loss=round(sum(self.losses) / max(len(self.losses), 1), 4),
                       lr=trainer.optimizers[0].param_groups[0]["lr"], s_per_step=round(dt, 3) if dt else None,
                       eta_h=round(dt * (self.a.max_steps - s) / 3600, 2) if dt else None,
                       gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), nonfinite=self.bad)
            self.losses = []
            with open(self.f, "a") as f:
                f.write(json.dumps(row) + "\n")

    def on_validation_end(self, trainer, model):
        m = {k: float(v) for k, v in trainer.callback_metrics.items() if "val" in k}
        with open(self.f, "a") as f:
            f.write(json.dumps(dict(t=time.strftime("%m-%d %H:%M:%S"), step=trainer.global_step, **m)) + "\n")


if __name__ == "__main__":
    main()
