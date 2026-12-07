"""RLDX-1.1 modality config for the AgiBot G2 (GENERAL_EMBODIMENT), passed with `--modality-config-path`.

TEMPLATE: written on a Mac without RLDX-1.1's code. The keys, groups, horizon and frame indices below are ours
and are checked against the converted dataset (tests/test_factory_lerobot21.py). The RLDX class and function
names in `_rldx_api()` follow the GR00T-N1.6-style API that RLDX-1.1 appears to share (ModalityConfig,
ActionConfig with ActionRepresentation / ActionType / ActionFormat, register_modality_config, EmbodimentTag):
every line marked TODO(laptop) must be confirmed against RLDX's own GR-1 config (arms + hands + waist, absolute
joints) in their repo before the first run. See roplay/factory/rldx/README.md.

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
# every action group: absolute joint targets (rad; grippers 0 open .. 1 closed), not end-effector poses
ACTION_REP, ACTION_TYPE, ACTION_FORMAT = "ABSOLUTE", "NON_EEF", "DEFAULT"

G2_MODALITY = {
    "video": {"delta_indices": list(OBS_INDICES), "modality_keys": list(VIDEO_KEYS)},
    "state": {"delta_indices": list(OBS_INDICES), "modality_keys": list(STATE_KEYS)},
    "action": {"delta_indices": list(range(ACTION_HORIZON)), "modality_keys": list(ACTION_KEYS),
               "action_configs": [{"rep": ACTION_REP, "type": ACTION_TYPE, "format": ACTION_FORMAT}
                                  for _ in ACTION_KEYS]},
    "language": {"delta_indices": [0], "modality_keys": list(LANGUAGE_KEYS)},
}


def _rldx_api():
    """RLDX's classes. TODO(laptop): confirm each import path and name against their GR-1 config."""
    from rldx.configs.data.embodiment_configs import register_modality_config  # TODO(laptop): module path
    from rldx.data.embodiment_tags import EmbodimentTag  # TODO(laptop): module path
    from rldx.data.types import (  # TODO(laptop): module path and the four class names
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
            action_configs=[  # TODO(laptop): field names rep / type / format, and the enum members' names
                ActionConfig(rep=getattr(ActionRepresentation, c["rep"]), type=getattr(ActionType, c["type"]),
                             format=getattr(ActionFormat, c["format"]))
                for c in m["action"]["action_configs"]
            ],
        ),
        "language": ModalityConfig(delta_indices=m["language"]["delta_indices"],
                                   modality_keys=m["language"]["modality_keys"]),
    }


def register() -> bool:
    """Register the G2 config under GENERAL_EMBODIMENT. False (with a warning) where RLDX isn't installed."""
    try:
        reg, EmbodimentTag, *_ = _rldx_api()
    except ImportError as e:
        warnings.warn(f"g2_config: RLDX-1.1 not importable here ({e}); the config was NOT registered. On the "
                      "training machine this must not happen: fix the TODO(laptop) imports.", stacklevel=2)
        return False
    reg(build(), embodiment_tag=getattr(EmbodimentTag, EMBODIMENT_TAG))  # TODO(laptop): keyword name
    return True


REGISTERED = register()
