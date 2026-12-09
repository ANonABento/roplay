"""RLDX-1.1 modality config for the AgiBot G2 (GENERAL_EMBODIMENT), passed with `--modality-config-path`.

VERIFIED 2026-12-07 against RLDX-1.1 (v1.1.0 source on the 5090 laptop): the imports, class names, field names
and `register_modality_config(config, embodiment_tag)` below are RLDX's own (same shape as their
rldx/configs/data/gr1_config.py), `load_modality_config_file()` registered this file under `general_embodiment`,
and a LoRA training step ran on a converted G2 dataset with it. See roplay/factory/rldx/README.md.

The keys, groups, horizon and frame indices are ours and are checked against the converted dataset
(tests/test_factory_lerobot21.py). `--video-length` / `--video-stride` on the command line set the video frame
indices; the base checkpoint's action_horizon is 16, matching ACTION_HORIZON.

Plain data first (no RLDX import needed), then the registration, which runs when RLDX loads this file.
"""

from __future__ import annotations

import warnings

# --- the data: must match meta/modality.json written by roplay/factory/episodes/lerobot21.py --------------------
EMBODIMENT_TAG = "GENERAL_EMBODIMENT"
# modality.json "video" short names -> dataset keys observation.images.<cam>
VIDEO_KEYS = ["head", "wrist_left", "wrist_right"]
# modality.json "state" / "action" groups of the 21-d G2 vector (adapter.py), in vector order
STATE_KEYS = ["left_arm", "right_arm", "grippers", "waist"]
ACTION_KEYS = ["left_arm", "right_arm", "grippers", "waist"]
LANGUAGE_KEYS = ["annotation.human.task_description"]
# 16 actions per chunk, as RLDX's own recipes. Those are 30 Hz (0.53 s ahead); our default 10 Hz data makes the
# same 16 steps 1.6 s ahead. Record at 30 Hz (teacher fps 30) to match their horizon in seconds.
ACTION_HORIZON = 16
OBS_INDICES = [0]  # one observation frame (current); matches --video-length 1
# every action group: joint targets (rad; grippers 0 open .. 1 closed), not end-effector poses. In the dataset
# they are absolute. The arms and waist are TRAINED as RELATIVE (target - the state at the chunk's start, RLDX's own
# conversion and meta/relative_stats.json; its server gives absolute targets back), as RLDX's humanoid configs do:
# trained as ABSOLUTE (run pick_v1_a, 12-07) the chunks carried ~0.05 rad of step-to-step noise, as large as the
# motion in a chunk, because the normalisation range was the joint's whole travel. Grippers stay ABSOLUTE.
ACTION_TYPE, ACTION_FORMAT = "NON_EEF", "DEFAULT"
ACTION_REPS = {"left_arm": "RELATIVE", "right_arm": "RELATIVE", "grippers": "ABSOLUTE", "waist": "RELATIVE"}

G2_MODALITY = {
    "video": {"delta_indices": list(OBS_INDICES), "modality_keys": list(VIDEO_KEYS)},
    "state": {"delta_indices": list(OBS_INDICES), "modality_keys": list(STATE_KEYS)},
    "action": {"delta_indices": list(range(ACTION_HORIZON)), "modality_keys": list(ACTION_KEYS),
               "action_configs": [{"rep": ACTION_REPS[k], "type": ACTION_TYPE, "format": ACTION_FORMAT}
                                  for k in ACTION_KEYS]},
    "language": {"delta_indices": [0], "modality_keys": list(LANGUAGE_KEYS)},
}


def _rldx_api():
    """RLDX's classes (paths and names as in RLDX-1.1's rldx/configs/data/gr1_config.py)."""
    from rldx.configs.data.embodiment_configs import register_modality_config
    from rldx.data.embodiment_tags import EmbodimentTag
    from rldx.data.types import (
        ActionConfig,
        ActionFormat,
        ActionRepresentation,
        ActionType,
        ModalityConfig,
    )

    return register_modality_config, EmbodimentTag, ModalityConfig, ActionConfig, ActionRepresentation, ActionType, ActionFormat


def build():
    """The config in RLDX's classes (needs RLDX installed)."""
    _, _, ModalityConfig, ActionConfig, ActionRepresentation, ActionType, ActionFormat = _rldx_api()
    m = G2_MODALITY
    return {
        "video": ModalityConfig(delta_indices=m["video"]["delta_indices"], modality_keys=m["video"]["modality_keys"]),
        "state": ModalityConfig(delta_indices=m["state"]["delta_indices"], modality_keys=m["state"]["modality_keys"]),
        "action": ModalityConfig(
            delta_indices=m["action"]["delta_indices"],
            modality_keys=m["action"]["modality_keys"],
            action_configs=[
                ActionConfig(rep=getattr(ActionRepresentation, c["rep"]), type=getattr(ActionType, c["type"]),
                             format=getattr(ActionFormat, c["format"]))
                for c in m["action"]["action_configs"]
            ],
        ),
        "language": ModalityConfig(delta_indices=m["language"]["delta_indices"],
                                   modality_keys=m["language"]["modality_keys"]),
    }


def register() -> bool:
    """Register the G2 config under GENERAL_EMBODIMENT. False (with a warning) where RLDX isn't installed.
    RLDX's register_modality_config asserts the tag is free, so a second load in one process is skipped here."""
    try:
        reg, EmbodimentTag, *_ = _rldx_api()
        from rldx.configs.data.embodiment_configs import MODALITY_CONFIGS
    except ImportError as e:
        warnings.warn(f"g2_config: RLDX-1.1 not importable here ({e}); the config was NOT registered.", stacklevel=2)
        return False
    tag = getattr(EmbodimentTag, EMBODIMENT_TAG)
    if tag.value in MODALITY_CONFIGS:
        if MODALITY_CONFIGS[tag.value] != build():
            raise RuntimeError(f"g2_config: {tag.value} is already registered with a different modality config")
        return True
    reg(build(), embodiment_tag=tag)
    return True


REGISTERED = register()
