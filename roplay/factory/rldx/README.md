# RLDX-1.1 student: from teacher episodes to a LoRA fine-tune

Steps for the training laptop (the 5090). Nothing here was run against RLDX-1.1: the dataset layout follows the
facts read from RLWRLD's repo (LeRobot v2.1 + `meta/modality.json`), and every flag or class name not confirmed
there is marked **UNVERIFIED**. Research notes: `docs/research/skill_factory_runner.md`, section
"RLDX-1.1 student: dataset".

## 0. Record teacher episodes (Mac or laptop)
30 Hz and 192x320 for all three cameras match RLDX's recipes (16-step chunks at 30 Hz) and its image rule
(<= 65,536 px, multiples of 32) without any resize on their side:

```
python scripts/factory/teacher_episodes.py --out <ds> --episodes N --fps 30 --image-size 192x320 \
    --no-depth --no-shadows          # --no-shadows: ~2.5x faster images, less realistic
```
or, in a factory job, `stage_options.teacher`: `{"fps": 30, "image_size": "192x320", "depth": false, ...}`.
10 Hz / default-size datasets convert too (the converter fits the videos to 192x320), but then a 16-step chunk is
1.6 s of motion instead of their 0.53 s.

## 1. Convert
Where pyarrow is installed (the laptop's training venv):
```
python scripts/factory/episodes_to_lerobot21.py --src <ds> --out <lr21>/g2_pick \
    --holdout-seeds 20-29          # whole table seeds -> <lr21>/g2_pick_heldout (open-loop eval only)
```
Defaults: successful episodes only (`--success teacher`: the planner's own `ok`; `state`: the factory gate's
state check; `both`), 192x320 squash, videos copied when already that size, depth dropped. It runs the checker at
the end; exit 0 = written and clean. On a Mac without pyarrow: add `--parquet stage`, copy the folder over, then
```
python scripts/factory/episodes_to_lerobot21.py --finish-parquet <lr21>/g2_pick <lr21>/g2_pick_heldout
python scripts/factory/check_lerobot21.py <lr21>/g2_pick <lr21>/g2_pick_heldout
```
(`--finish-parquet` and the checker load `roplay/factory/episodes/lerobot21.py` by path: numpy + pyarrow + cv2
are enough, no other roplay dependency.)

Check by hand once, in the RLDX venv (UNVERIFIED: that RLDX's loader accepts it as is):
```
python -c "import pandas as pd, numpy as np; d = pd.read_parquet('<lr21>/g2_pick/data/chunk-000/episode_000000.parquet'); print(d.dtypes); print(np.stack(d['action']).shape)"
```

## 2. The modality config
`roplay/factory/rldx/g2_config.py` is a template: the data (video keys `head`, `wrist_left`, `wrist_right`; state
and action groups `left_arm`, `right_arm`, `grippers`, `waist`; language `annotation.human.task_description`;
ABSOLUTE + NON_EEF for every action group; 16-step horizon; observation index [0]) is ours and tested against the
converted `meta/modality.json`. Before the first run, open RLDX's GR-1 config (arms + hands + waist, absolute
joints) and fix every `TODO(laptop)` line: the import paths, the class names (`ModalityConfig`, `ActionConfig`,
`ActionRepresentation`, `ActionType`, `ActionFormat`, `register_modality_config`, `EmbodimentTag`), the
`action_configs` field names, and the `embodiment_tag=` keyword. Then
```
python -c "import runpy; m = runpy.run_path('roplay/factory/rldx/g2_config.py'); print(m['REGISTERED'])"   # must print True
```

## 3. One-step dry run
```
torchrun --nproc_per_node=1 rldx/experiment/launch_train.py \
    --base-model-path RLWRLD/RLDX-1.1-PT-IMG \
    data:paths --data.paths <lr21>/g2_pick \
    --data.embodiment-tag GENERAL_EMBODIMENT \
    --modality-config-path <roplay>/roplay/factory/rldx/g2_config.py \
    --video-length 1 \
    action-model-lora:on backbone-lora:on \
    --max-steps 1 --global-batch-size 1 --save-only-model \
    --output-dir <runs>/g2_pick_dry            # UNVERIFIED flag name
```
Known from their repo: `torchrun ... launch_train.py`, `--base-model-path RLWRLD/RLDX-1.1-PT-IMG`,
`data:paths --data.paths`, `--data.embodiment-tag GENERAL_EMBODIMENT`, `--modality-config-path`, `--video-length 1`,
`action-model-lora:on backbone-lora:on`, `--save-only-model`, `--max-steps`, `--global-batch-size`.
UNVERIFIED: `--output-dir`; whether the subcommand order (`data:paths` before the LoRA switches) matters; whether
`GENERAL_EMBODIMENT` needs the config registered at import (our template registers when the file is loaded).
Pass: one step without a key / shape error, a checkpoint folder written.

## 4. LoRA fine-tune
Same command without `--max-steps 1 --global-batch-size 1`, with the step count and batch size of their GR-1 recipe
(UNVERIFIED: not read yet; take them from the recipe file next to the GR-1 config). Keep `--save-only-model`.

## 5. Back to the factory
The gate (`roplay/factory/gate.py`) runs a student through the registry in the twin. A RLDX student is a
`roplay_episodes/1` policy (`obs_format`), but today the gate builds frames at 10 Hz and the default image sizes:
a 30 Hz / 192x320 student needs the gate's recorder to take the dataset's fps and image size, and `run_policy` to
run a rate that does not divide the 100 Hz servo (30 Hz = 3.33 ticks per action). Both are open (see the research
doc).

## Open questions for the laptop
- How RLDX normalises a dimension with q01 == q99 (the waist is constant in torso-off data; the checker warns).
- Whether RLDX reads `meta/stats.json` as written, or recomputes it.
- The `modality.json` video entry shape (`{"original_key": "observation.images.head"}`, GR00T's convention).
- Whether `video.codec` must be `h264` or `avc1` in info.json, and whether torchcodec on the laptop decodes the
  copied OpenCV videos (keyframe every 30 frames) as fast as the ffmpeg ones (keyframe every 2).
